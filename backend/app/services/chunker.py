"""
Enterprise-grade semantic chunker for MANTHAN RAG.

Improvements over naive word-count chunker:
- Sentence-boundary aware splits (never mid-sentence)
- Section-boundary hard breaks (headers never merged across)
- Context prefix enrichment (section breadcrumb prepended to each chunk)
- List block coalescing (consecutive list items = one logical unit)
- image_analysis blocks preserved whole
- Sentence-level overlap (last N complete sentences, not token window)
- Rich chunk_metadata for downstream filtering
"""
import logging
import re
from typing import Optional

from app.config import settings
from app.models.document import Chunk, LegalClause, ParsedDocument, TextBlock

logger = logging.getLogger(__name__)

# ── Legal clause boundary patterns ───────────────────────────────────────────
CLAUSE_PATTERNS = [
    r"^\d+(\.\d+)*\s+[A-Z]",
    r"^(Article|Section|Clause|Schedule|Annexure|Exhibit)\s+\w",
    r"^[IVXLC]+\.\s+[A-Z]",
    r"^[A-Z][A-Z ]{3,}$",
]
CLAUSE_RE = re.compile("|".join(CLAUSE_PATTERNS), re.MULTILINE)

# ── Sentence splitter ─────────────────────────────────────────────────────────
_SENT_END = re.compile(r'(?<=[.!?])(?:\s+|$)')


def _split_sentences(text: str) -> list[str]:
    """Split text into sentences, preserving non-empty results."""
    raw = _SENT_END.split(text)
    return [s.strip() for s in raw if s.strip()]


def _token_count(text: str) -> int:
    return max(1, len(text.split()))


def _build_context_prefix(section_path: list[str]) -> str:
    """Build retrieval-boosting prefix from section hierarchy."""
    if not section_path:
        return ""
    return "Context: " + " > ".join(section_path) + "\n\n"


# ─────────────────────────────────────────────────────────────────────────────
# Public API
# ─────────────────────────────────────────────────────────────────────────────

def chunk_document(parsed_doc: ParsedDocument, document_type: str) -> list[Chunk]:
    if document_type == "legal":
        return _chunk_by_clauses(parsed_doc)
    elif document_type == "financial":
        return _chunk_financial(parsed_doc)
    else:
        return _chunk_semantic(parsed_doc)


def extract_legal_clauses(parsed_doc: ParsedDocument) -> list[LegalClause]:
    clauses: list[LegalClause] = []
    blocks = parsed_doc.text_blocks
    if not blocks:
        return clauses

    current_texts: list[str] = []
    current_num: Optional[str] = None
    current_title: Optional[str] = None
    current_page = blocks[0].page_number
    current_pages: list[int] = []
    section_path: list[str] = []
    clause_index = 0

    def flush() -> None:
        nonlocal clause_index
        if current_texts:
            clauses.append(LegalClause(
                clause_index=clause_index,
                clause_text=" ".join(current_texts).strip(),
                clause_number=current_num,
                clause_title=current_title,
                page_number=current_page,
                page_numbers=sorted(set(current_pages)),
                section_path=list(section_path),
            ))
            clause_index += 1

    for block in blocks:
        text = block.text.strip()
        if not text:
            continue
        is_boundary = bool(CLAUSE_RE.match(text)) or block.block_type == "header"
        if is_boundary and current_texts:
            flush()
            current_texts = []
            current_pages = []
            m = re.match(r"^(\d+(\.\d+)*|[IVXLC]+\.?)\s+(.*)", text)
            if m:
                current_num = m.group(1)
                current_title = m.group(3)[:100]
            else:
                current_num = None
                current_title = text[:100]
            if block.section_title and block.section_title not in section_path:
                section_path.append(block.section_title)
        current_texts.append(text)
        current_pages.append(block.page_number)
        current_page = block.page_number

    flush()
    return clauses


# ─────────────────────────────────────────────────────────────────────────────
# Chunking strategies
# ─────────────────────────────────────────────────────────────────────────────

def _chunk_semantic(parsed_doc: ParsedDocument) -> list[Chunk]:
    """
    Enterprise semantic chunker.
    - Groups blocks into logical units (respecting section boundaries and list coalescing)
    - Splits oversized units at sentence boundaries
    - Applies sentence-level overlap between adjacent chunks
    - Enriches each chunk with section breadcrumb context prefix
    - Fallback: if chunking yields nothing but raw_text exists, emit the whole
      document as one chunk (handles short files below MIN_CHUNK_SIZE_TOKENS).
    """
    target = settings.CHUNK_SIZE_TOKENS
    overlap_tokens = settings.CHUNK_OVERLAP_TOKENS
    min_tokens = settings.MIN_CHUNK_SIZE_TOKENS

    logical_units = _build_logical_units(parsed_doc.text_blocks)
    if not logical_units:
        # No logical units at all — fall through to raw_text fallback below.
        raw_chunks = []
    else:
        raw_chunks = _units_to_raw_chunks(logical_units, target, min_tokens)

    chunks = _apply_overlap_and_enrich(raw_chunks, overlap_tokens, min_tokens)

    # Fallback: very short documents (below min_tokens after all filtering) would
    # produce 0 chunks.  Emit the whole raw_text as a single chunk so the document
    # is still queryable.
    if not chunks and parsed_doc.raw_text and parsed_doc.raw_text.strip():
        fallback_text = parsed_doc.raw_text.strip()
        chunks = [Chunk(
            chunk_index=0,
            chunk_text=fallback_text,
            page_number=1,
            page_numbers=[1],
            section_title=None,
            section_level=None,
            semantic_type="paragraph",
            keywords=_extract_keywords(fallback_text),
            token_count=_token_count(fallback_text),
            chunk_metadata={"block_types": ["paragraph"], "has_image_content": False,
                            "fallback_whole_doc": True},
        )]
        logger.debug("[%s] Short document fallback: emitting whole raw_text as 1 chunk (%d tokens)",
                     parsed_doc.doc_id, _token_count(fallback_text))

    return chunks


def _chunk_financial(parsed_doc: ParsedDocument) -> list[Chunk]:
    """Financial: same as semantic but exclude captions (tables stored separately)."""
    filtered_blocks = [b for b in parsed_doc.text_blocks if b.block_type != "caption"]
    filtered_doc = ParsedDocument(
        doc_id=parsed_doc.doc_id,
        filename=parsed_doc.filename,
        raw_text=parsed_doc.raw_text,
        text_blocks=filtered_blocks,
        tables=[],
        page_count=parsed_doc.page_count,
        word_count=parsed_doc.word_count,
        has_tables=False,
        has_images=parsed_doc.has_images,
        image_page_numbers=parsed_doc.image_page_numbers,
        metadata=parsed_doc.metadata,
    )
    return _chunk_semantic(filtered_doc)


def _chunk_by_clauses(parsed_doc: ParsedDocument) -> list[Chunk]:
    clauses = extract_legal_clauses(parsed_doc)
    chunks: list[Chunk] = []
    for c in clauses:
        words = c.clause_text.split()
        if len(words) < 5:
            continue
        prefix = _build_context_prefix(c.section_path) if c.section_path else ""
        enriched = prefix + c.clause_text
        chunks.append(Chunk(
            chunk_index=c.clause_index,
            chunk_text=enriched,
            page_number=c.page_number,
            page_numbers=c.page_numbers,
            section_title=c.clause_title or c.clause_number,
            section_level=None,
            semantic_type="clause",
            keywords=_extract_keywords(c.clause_text),
            token_count=_token_count(enriched),
            chunk_metadata={
                "section_path": c.section_path,
                "clause_number": c.clause_number,
                "block_types": ["clause"],
                "has_image_content": False,
            },
        ))
    return chunks


# ─────────────────────────────────────────────────────────────────────────────
# Logical unit builder
# ─────────────────────────────────────────────────────────────────────────────

class _LogicalUnit:
    """A semantically coherent group of blocks within one section."""
    __slots__ = ("texts", "pages", "section_path", "block_types", "is_image_analysis")

    def __init__(self) -> None:
        self.texts: list[str] = []
        self.pages: list[int] = []
        self.section_path: list[str] = []
        self.block_types: list[str] = []
        self.is_image_analysis: bool = False

    def add(self, block: TextBlock) -> None:
        self.texts.append(block.text.strip())
        self.pages.append(block.page_number)
        self.block_types.append(block.block_type)
        if block.block_type == "image_analysis":
            self.is_image_analysis = True

    @property
    def text(self) -> str:
        return " ".join(self.texts)

    @property
    def token_count(self) -> int:
        return _token_count(self.text)

    @property
    def page_number(self) -> int:
        return self.pages[0] if self.pages else 1

    @property
    def page_numbers(self) -> list[int]:
        return sorted(set(self.pages))

    @property
    def section_title(self) -> Optional[str]:
        return self.section_path[-1] if self.section_path else None


def _build_logical_units(blocks: list[TextBlock]) -> list[_LogicalUnit]:
    """
    Coalesce blocks into logical units:
    - Headers create section boundaries and start a new unit
    - Consecutive list items are merged into one unit
    - image_analysis blocks become their own unit (never split)
    - Paragraphs accumulate within the current section
    """
    units: list[_LogicalUnit] = []
    current: Optional[_LogicalUnit] = None
    section_path: list[str] = []
    in_list = False

    def new_unit() -> _LogicalUnit:
        u = _LogicalUnit()
        u.section_path = list(section_path)
        return u

    def push(u: _LogicalUnit) -> None:
        if u.texts:
            units.append(u)

    for block in blocks:
        text = block.text.strip()
        if len(text.split()) < 2:
            continue

        if block.block_type == "header":
            # Flush current, update section path, start fresh
            if current:
                push(current)
            # Maintain section hierarchy by level
            level = block.section_level or 1
            # Trim path to current level
            section_path = section_path[: level - 1]
            section_path.append(text)
            in_list = False
            current = new_unit()
            # Header text itself included as context hint — don't add to unit text
            # (it's captured in section_path for prefix generation)
            continue

        if block.block_type == "image_analysis":
            # Flush current, store image block alone
            if current:
                push(current)
            img_unit = new_unit()
            img_unit.add(block)
            push(img_unit)
            current = new_unit()
            in_list = False
            continue

        if block.block_type == "list":
            if not in_list:
                # Start a new list unit
                if current and current.texts and not all(t == "list" for t in current.block_types):
                    push(current)
                    current = new_unit()
                in_list = True
            if current is None:
                current = new_unit()
            current.add(block)
            continue

        # Regular paragraph
        in_list = False
        if current is None:
            current = new_unit()
        current.add(block)

    if current:
        push(current)

    return units


# ─────────────────────────────────────────────────────────────────────────────
# Units → raw chunks (sentence-boundary aware)
# ─────────────────────────────────────────────────────────────────────────────

class _RawChunk:
    __slots__ = ("sentences", "pages", "section_path", "block_types", "is_image_analysis")

    def __init__(self, unit: _LogicalUnit) -> None:
        self.sentences: list[str] = []
        self.pages: list[int] = list(unit.pages)
        self.section_path: list[str] = list(unit.section_path)
        self.block_types: list[str] = list(unit.block_types)
        self.is_image_analysis: bool = unit.is_image_analysis

    @property
    def text(self) -> str:
        return " ".join(self.sentences)

    @property
    def token_count(self) -> int:
        return _token_count(self.text)

    @property
    def page_number(self) -> int:
        return self.pages[0] if self.pages else 1

    @property
    def page_numbers(self) -> list[int]:
        return sorted(set(self.pages))


def _units_to_raw_chunks(
    units: list[_LogicalUnit],
    target: int,
    min_tokens: int,
) -> list[_RawChunk]:
    """
    Convert logical units to raw chunks. Units smaller than target are merged
    across sections only when they are adjacent and both tiny. Oversized units
    are split at sentence boundaries.
    """
    raw: list[_RawChunk] = []

    for unit in units:
        if unit.is_image_analysis:
            rc = _RawChunk(unit)
            rc.sentences = [unit.text]
            raw.append(rc)
            continue

        sentences = _split_sentences(unit.text)
        if not sentences:
            continue

        if unit.token_count <= target:
            # Unit fits — but try to merge with previous tiny chunk if same section
            if (raw and
                    raw[-1].token_count + unit.token_count <= target and
                    raw[-1].section_path == unit.section_path and
                    not raw[-1].is_image_analysis):
                raw[-1].sentences.extend(sentences)
                raw[-1].pages.extend(unit.pages)
                raw[-1].block_types.extend(unit.block_types)
            else:
                rc = _RawChunk(unit)
                rc.sentences = sentences
                raw.append(rc)
        else:
            # Split oversized unit at sentence boundaries
            current_rc = _RawChunk(unit)
            current_rc.pages = []
            token_acc = 0
            for sent in sentences:
                tc = _token_count(sent)
                if token_acc + tc > target and current_rc.sentences:
                    raw.append(current_rc)
                    current_rc = _RawChunk(unit)
                    current_rc.pages = []
                    token_acc = 0
                current_rc.sentences.append(sent)
                current_rc.pages.extend(unit.pages)
                token_acc += tc
            if current_rc.sentences:
                raw.append(current_rc)

    # Drop degenerate chunks
    raw = [rc for rc in raw if rc.token_count >= min_tokens]
    return raw


# ─────────────────────────────────────────────────────────────────────────────
# Overlap + context enrichment → final Chunk objects
# ─────────────────────────────────────────────────────────────────────────────

def _apply_overlap_and_enrich(
    raw: list[_RawChunk],
    overlap_tokens: int,
    min_tokens: int,
) -> list[Chunk]:
    chunks: list[Chunk] = []

    for idx, rc in enumerate(raw):
        sentences = list(rc.sentences)

        # Prepend tail sentences from previous chunk as overlap
        if idx > 0 and not rc.is_image_analysis and not raw[idx - 1].is_image_analysis:
            prev_sents = raw[idx - 1].sentences
            overlap_sents: list[str] = []
            acc = 0
            for s in reversed(prev_sents):
                tc = _token_count(s)
                if acc + tc > overlap_tokens:
                    break
                overlap_sents.insert(0, s)
                acc += tc
            sentences = overlap_sents + sentences

        core_text = " ".join(sentences)
        prefix = _build_context_prefix(rc.section_path)
        enriched_text = prefix + core_text

        section_title = rc.section_path[-1] if rc.section_path else None
        section_level = len(rc.section_path) if rc.section_path else None
        semantic_type = "image_analysis" if rc.is_image_analysis else (
            "list" if "list" in rc.block_types else "paragraph"
        )

        chunks.append(Chunk(
            chunk_index=idx,
            chunk_text=enriched_text,
            page_number=rc.page_number,
            page_numbers=rc.page_numbers,
            section_title=section_title,
            section_level=section_level,
            semantic_type=semantic_type,
            keywords=_extract_keywords(core_text),
            token_count=_token_count(enriched_text),
            chunk_metadata={
                "section_path": rc.section_path,
                "block_types": list(set(rc.block_types)),
                "has_image_content": rc.is_image_analysis,
                "overlap_applied": idx > 0 and not rc.is_image_analysis,
            },
        ))

    return chunks


# ─────────────────────────────────────────────────────────────────────────────
# Keyword extraction
# ─────────────────────────────────────────────────────────────────────────────

_STOPWORDS = {
    "the", "a", "an", "and", "or", "but", "in", "on", "at", "to", "for",
    "of", "with", "by", "from", "is", "are", "was", "were", "be", "been",
    "that", "this", "it", "its", "as", "not", "no", "shall", "will", "may",
    "which", "who", "any", "all", "each", "such", "their", "has", "have",
    "had", "do", "does", "did", "would", "could", "should", "also", "than",
    "then", "when", "where", "into", "upon", "under", "over", "about",
}


def _extract_keywords(text: str, max_kw: int = 10) -> list[str]:
    words = re.findall(r"\b[a-zA-Z]{4,}\b", text.lower())
    freq: dict[str, int] = {}
    for w in words:
        if w not in _STOPWORDS:
            freq[w] = freq.get(w, 0) + 1
    # Also score bigrams
    tokens = [w for w in words if w not in _STOPWORDS]
    for i in range(len(tokens) - 1):
        bg = tokens[i] + "_" + tokens[i + 1]
        freq[bg] = freq.get(bg, 0) + 1
    return [w for w, _ in sorted(freq.items(), key=lambda x: -x[1])[:max_kw]]
