"""
Query intent classifier — decides which stores likely hold the answer so
retrieval can route to them (precision + speed) while staying recall-safe:
ambiguous queries fall back to searching all stores. Gemma-4 with a
keyword-based fallback when the endpoint is unavailable or errors.
"""
import json
import logging
import re

import httpx

from app.config import settings

logger = logging.getLogger(__name__)

ALL_STORES = ["vector", "clause", "research", "table", "image"]

# keyword → (stores to ensure, doc_types) ; matched groups are unioned
_LEGAL_KW = ("clause", "contract", "agreement", "liability", "indemnif", "termination",
             "obligation", "governing law", "confidential", "warrant", "dispute", "breach")
_FINANCIAL_KW = ("revenue", "profit", "ebitda", "fiscal", "quarter", "balance sheet",
                 "cash flow", "margin", "table", "financial", "earnings", "income statement")
_RESEARCH_KW = ("study", "methodology", "hypothesis", "experiment", "citation", "doi",
                "abstract", "findings", "literature", "dataset", "p-value", "research")
_VISUAL_KW = ("chart", "graph", "figure", "image", "diagram", "plot", "visual", "picture",
              "screenshot", "infographic")
_POLICY_KW = ("policy", "procedure", "sop", "guideline", "compliance", "governance",
              "standard operating", "handbook")

SYSTEM_PROMPT = (
    "You classify a search query to route it to the right document stores in a "
    "RAG system. Stores: vector (policy/general text), clause (legal/contract), "
    "research (scientific papers), table (financial tables/numbers), image "
    "(figures/charts). Respond with ONLY JSON: "
    '{"stores": ["..."], "doc_types": ["policy|financial|legal|research|entity"] or null, '
    '"confidence": 0..1, "reasoning": "..."}. Include every store that might hold the '
    "answer. If unsure, return all stores and null doc_types with low confidence."
)


def _rule_based_intent(query: str) -> dict:
    q = query.lower()
    stores: set[str] = set()
    doc_types: set[str] = set()

    def hit(kws):
        return any(k in q for k in kws)

    if hit(_LEGAL_KW):
        stores.add("clause"); doc_types.add("legal")
    if hit(_FINANCIAL_KW):
        stores.update(("table", "vector")); doc_types.add("financial")
    if hit(_RESEARCH_KW):
        stores.add("research"); doc_types.add("research")
    if hit(_VISUAL_KW):
        stores.update(("image", "table", "vector"))
    if hit(_POLICY_KW):
        stores.add("vector"); doc_types.add("policy")

    if not stores:
        # Ambiguous — recall-safe: search everything, low confidence.
        return {"stores": list(ALL_STORES), "doc_types": None, "confidence": 0.4,
                "used_fallback": True}

    return {
        "stores": sorted(stores),
        "doc_types": sorted(doc_types) or None,
        "confidence": 0.7,
        "used_fallback": True,
    }


def _parse_intent(raw: str) -> dict | None:
    cleaned = re.sub(r"```(?:json)?", "", raw).strip().rstrip("`").strip()
    try:
        obj = json.loads(cleaned)
    except json.JSONDecodeError:
        m = re.search(r"\{.*\}", cleaned, re.DOTALL)
        if not m:
            return None
        try:
            obj = json.loads(m.group())
        except json.JSONDecodeError:
            return None
    stores = [s for s in obj.get("stores", []) if s in ALL_STORES]
    if not stores:
        return None
    dts = obj.get("doc_types") or None
    return {
        "stores": stores,
        "doc_types": dts,
        "confidence": float(obj.get("confidence", 0.5)),
        "used_fallback": False,
    }


def classify_intent(query: str) -> dict:
    """Return {stores, doc_types, confidence, used_fallback}. Recall-safe."""
    if not settings.GEMMA4_BASE_URL:
        return _rule_based_intent(query)

    try:
        base = settings.GEMMA4_BASE_URL.rstrip("/")
        headers = {"Content-Type": "application/json"}
        if settings.GEMMA4_API_KEY:
            headers["Authorization"] = f"Bearer {settings.GEMMA4_API_KEY}"
        payload = {
            "model": settings.GEMMA4_MODEL_NAME,
            "messages": [
                {"role": "system", "content": SYSTEM_PROMPT},
                {"role": "user", "content": query},
            ],
            "max_tokens": 256,
            "temperature": 0.0,
        }
        with httpx.Client(timeout=settings.GEMMA4_TIMEOUT_SECONDS) as client:
            resp = client.post(f"{base}/chat/completions", json=payload, headers=headers)
            resp.raise_for_status()
        content = resp.json()["choices"][0]["message"]["content"]
        parsed = _parse_intent(content)
        if parsed:
            return parsed
        logger.warning("Intent parse failed — using rule-based fallback")
    except Exception as exc:
        logger.warning("Intent classification failed (%s) — using rule-based fallback", exc)

    return _rule_based_intent(query)
