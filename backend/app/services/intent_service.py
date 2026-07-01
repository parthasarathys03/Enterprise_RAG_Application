"""
Query intent classifier — decides which stores likely hold the answer so
retrieval can route to them (precision + speed) while staying recall-safe:
ambiguous queries fall back to searching all stores. Gemma-4 with a
keyword-based fallback when the endpoint is unavailable or errors.
"""
import json
import logging
import re

from app.config import settings
from app.services import gemma_client

logger = logging.getLogger(__name__)

# image_store is NOT a searchable store (migration 008 — pure repository, no
# embedding). Image-derived searchable content lives in the destination stores
# (table/vector/clause/document), so visual queries route there.
ALL_STORES = ["vector", "clause", "research", "table"]

# keyword → content category. Each category maps to its MINIMAL, content-precise
# store set so a clearly single-content query routes to one store (precision)
# rather than always spilling into vector.
# A dedicated table signal is kept separate from broader "financial" wording:
# "show me the X table" must hit table_store ONLY, while "Q3 revenue" (which may
# live in narrative text too) stays table+vector.
_TABLE_KW = ("table", "tabular", "spreadsheet", "row of", "column", "cell value",
             "line item", "line items")
_LEGAL_KW = ("clause", "contract", "agreement", "liability", "indemnif", "termination",
             "obligation", "governing law", "confidential", "warrant", "dispute", "breach")
_FINANCIAL_KW = ("revenue", "profit", "ebitda", "fiscal", "quarter", "balance sheet",
                 "cash flow", "margin", "financial", "earnings", "income statement")
_RESEARCH_KW = ("study", "methodology", "hypothesis", "experiment", "citation", "doi",
                "abstract", "findings", "literature", "dataset", "p-value", "research")
_VISUAL_KW = ("chart", "graph", "figure", "image", "diagram", "plot", "visual", "picture",
              "screenshot", "infographic")
_POLICY_KW = ("policy", "procedure", "sop", "guideline", "compliance", "governance",
              "standard operating", "handbook")

SYSTEM_PROMPT = (
    "You classify a search query to route it to the right document stores in a "
    "RAG system. Stores: vector (policy/general text), clause (legal/contract), "
    "research (scientific papers), table (financial/numeric tables, charts and "
    "figures with data). Respond with ONLY JSON: "
    '{"stores": ["..."], "doc_types": ["policy|financial|legal|research|entity"] or null, '
    '"confidence": 0..1, "reasoning": "..."}. Return the MINIMAL set of stores that '
    "clearly match the query — if it asks about a table, numbers, a chart or a figure, "
    'return just ["table"]; about a contract clause, just ["clause"]. Use high '
    "confidence (>=0.8) for an unambiguous single-content query. Only when genuinely "
    "unsure, return all stores with low confidence (<0.5)."
)


def _rule_based_intent(query: str) -> dict:
    q = query.lower()

    def hit(kws):
        return any(k in q for k in kws)

    # category -> minimal store set
    matched: dict[str, set[str]] = {}
    doc_types: set[str] = set()

    if hit(_TABLE_KW):
        matched["table"] = {"table"}
    if hit(_FINANCIAL_KW):
        matched["financial"] = {"table", "vector"}; doc_types.add("financial")
    if hit(_LEGAL_KW):
        matched["legal"] = {"clause"}; doc_types.add("legal")
    if hit(_RESEARCH_KW):
        matched["research"] = {"research"}; doc_types.add("research")
    if hit(_VISUAL_KW):
        # Charts/figures with real data were cross-stored to table_store; any
        # descriptive text lives in vector_store. image_store is not searchable.
        matched["visual"] = {"table", "vector"}
    if hit(_POLICY_KW):
        matched["policy"] = {"vector"}; doc_types.add("policy")

    if not matched:
        # Ambiguous — recall-safe: search everything, low confidence.
        return {"stores": list(ALL_STORES), "doc_types": None, "confidence": 0.4,
                "used_fallback": True}

    stores = set().union(*matched.values())
    # One unambiguous content signal → high confidence + minimal stores; multiple
    # signals → union with medium confidence (still narrower than "all").
    confidence = 0.85 if len(matched) == 1 else 0.65
    return {
        "stores": sorted(stores),
        "doc_types": sorted(doc_types) or None,
        "confidence": confidence,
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
    """Return {stores, doc_types, confidence, used_fallback}. Recall-safe.

    Defaults to the instant rule-based classifier. The LLM path adds a full Gemma
    round-trip on the query's critical path, so it's gated behind INTENT_USE_LLM —
    only worth it when store-routing precision matters more than latency.
    """
    if not settings.INTENT_USE_LLM or not settings.GEMMA4_BASE_URL:
        return _rule_based_intent(query)

    try:
        content = gemma_client.chat(
            messages=[
                {"role": "system", "content": SYSTEM_PROMPT},
                {"role": "user", "content": query},
            ],
            max_tokens=256,
            temperature=0.0,
        )
        parsed = _parse_intent(content)
        if parsed:
            return parsed
        logger.warning("Intent parse failed — using rule-based fallback")
    except Exception as exc:
        logger.warning("Intent classification failed (%s) — using rule-based fallback", exc)

    return _rule_based_intent(query)
