"""
Semantic chunker — converts a ParsedDocument into Chunks.

Strategy per document type:
  - policy / entity / research: group text blocks by semantic similarity,
    target CHUNK_SIZE_TOKENS tokens, CHUNK_OVERLAP_TOKENS overlap.
  - legal: split by clause boundaries (numbered headings, Article patterns).
  - financial: text blocks → vector_store chunks; tables handled separately.
"""
import logging
import re
from typing import Optional

from app.config import settings
from app.models.document import Chunk, LegalClause, ParsedDocument, TextBlock

logger = logging.getLogger(__name__)

# Clause boundary detection patterns (legal documents)
CLAUSE_PATTERNS = [
    r"^\d+(\.\d+)*\s+[A-Z]",          # 1.2.3 HEADING
    r"^(Article|Section|Clause)\s+\w", # Article III
    r"^[IVXLC]+\.\s+[A-Z]",           # IV. DEFINITIONS
    r"^[A-Z][A-Z ]{3,}$",             # ALL CAPS HEADING
]
CLAUSE_RE = re.compile("|".join(CLAUSE_PATTERNS), re.MULTILINE)


def chunk_document(parsed_doc: ParsedDocument, document_type: str) -> list[Chunk]:
    if document_type == "legal":
        return _chunk_by_clauses(parsed_doc)
    elif document_type == "financial":
        return _chunk_text_blocks(parsed_doc)  # tables handled by storage_service
    else:
        return _chunk_semantic(parsed_doc)


def extract_legal_clauses(parsed_doc: ParsedDocument) -> list[LegalClause]:
    """
    For legal documents — extract raw clause blocks before Gemma enrichment.
    These become clause_store records (not vector_store).
    """
    clauses: list[LegalClause] = []
    blocks = parsed_doc.text_blocks
    if not blocks:
        return clauses

    current_clause_texts: list[str] = []
    current_clause_num: Optional[str] = None
    current_clause_title: Optional[str] = None
    current_page = blocks[0].page_number
    current_pages: list[int] = []
    current_section_path: list[str] = []
    clause_index = 0

    def flush():
        nonlocal clause_index
        if current_clause_texts:
            clauses.append(LegalClause(
                clause_index=clause_index,
                clause_text=" ".join(current_clause_texts).strip(),
                clause_number=current_clause_num,
                clause_title=current_clause_title,
                page_number=current_page,
                page_numbers=sorted(set(current_pages)),
                section_path=list(current_section_path),
            ))
            clause_index += 1

    for block in blocks:
        text = block.text.strip()
        if not text:
            continue

        is_boundary = bool(CLAUSE_RE.match(text)) or block.block_type == "header"

        if is_boundary and current_clause_texts:
            flush()
            current_clause_texts = []
            current_pages = []
            # Try to extract clause number
            m = re.match(r"^(\d+(\.\d+)*|[IVXLC]+\.?)\s+(.*)", text)
            if m:
                current_clause_num = m.group(1)
                current_clause_title = m.group(3)[:80]
            else:
                current_clause_num = None
                current_clause_title = text[:80]
            if block.section_title:
                if block.section_title not in current_section_path:
                    current_section_path.append(block.section_title)

        current_clause_texts.append(text)
        current_pages.append(block.page_number)
        if block.page_number:
            current_page = block.page_number

    flush()
    return clauses


def _chunk_by_clauses(parsed_doc: ParsedDocument) -> list[Chunk]:
    """Legal doc — each clause becomes a chunk for embedding."""
    clauses = extract_legal_clauses(parsed_doc)
    chunks: list[Chunk] = []
    for c in clauses:
        if len(c.clause_text.split()) < 5:
            continue
        chunks.append(Chunk(
            chunk_index=c.clause_index,
            chunk_text=c.clause_text,
            page_number=c.page_number,
            page_numbers=c.page_numbers,
            section_title=c.clause_title or c.clause_number,
            section_level=None,
            semantic_type="paragraph",
            keywords=_extract_keywords(c.clause_text),
            token_count=len(c.clause_text.split()),
        ))
    return chunks


def _chunk_semantic(parsed_doc: ParsedDocument) -> list[Chunk]:
    """
    Default semantic chunker for policy/research/entity documents.
    Groups text blocks into chunks targeting CHUNK_SIZE_TOKENS tokens,
    with CHUNK_OVERLAP_TOKENS token overlap between adjacent chunks.
    """
    target = settings.CHUNK_SIZE_TOKENS
    overlap = settings.CHUNK_OVERLAP_TOKENS
    min_size = settings.MIN_CHUNK_SIZE_TOKENS

    blocks = [b for b in parsed_doc.text_blocks if len(b.text.split()) >= 3]
    if not blocks:
        return []

    chunks: list[Chunk] = []
    chunk_index = 0
    i = 0

    while i < len(blocks):
        group: list[TextBlock] = []
        token_sum = 0
        j = i

        while j < len(blocks) and token_sum < target:
            group.append(blocks[j])
            token_sum += blocks[j].token_count
            j += 1

        if token_sum < min_size and chunks:
            # Merge tiny final group into previous chunk
            prev = chunks[-1]
            merged_text = prev.chunk_text + "\n\n" + " ".join(b.text for b in group)
            chunks[-1] = Chunk(
                chunk_index=prev.chunk_index,
                chunk_text=merged_text,
                page_number=prev.page_number,
                page_numbers=sorted(set(prev.page_numbers + [b.page_number for b in group])),
                section_title=prev.section_title,
                section_level=prev.section_level,
                semantic_type=prev.semantic_type,
                keywords=list(set(prev.keywords + _extract_keywords(merged_text))),
                token_count=len(merged_text.split()),
            )
            break

        chunk_text = " ".join(b.text for b in group)
        page_numbers = sorted(set(b.page_number for b in group))
        section_title = next((b.section_title for b in group if b.section_title), None)
        section_level = next((b.section_level for b in group if b.section_level), None)
        semantic_type = group[0].block_type if group else "paragraph"

        chunks.append(Chunk(
            chunk_index=chunk_index,
            chunk_text=chunk_text,
            page_number=page_numbers[0] if page_numbers else 1,
            page_numbers=page_numbers,
            section_title=section_title,
            section_level=section_level,
            semantic_type=semantic_type,
            keywords=_extract_keywords(chunk_text),
            token_count=token_sum,
        ))
        chunk_index += 1

        # Overlap: step back by overlap tokens
        overlap_tokens = 0
        back = j - 1
        while back >= i and overlap_tokens < overlap:
            overlap_tokens += blocks[back].token_count
            back -= 1
        i = max(i + 1, back + 1)

    return chunks


def _chunk_text_blocks(parsed_doc: ParsedDocument) -> list[Chunk]:
    """Financial docs — chunk text blocks only; tables go to table_store."""
    # Use same semantic chunker but filter to text blocks only
    text_only = ParsedDocument(
        doc_id=parsed_doc.doc_id,
        filename=parsed_doc.filename,
        raw_text=parsed_doc.raw_text,
        text_blocks=[b for b in parsed_doc.text_blocks if b.block_type != "caption"],
        tables=[],
        page_count=parsed_doc.page_count,
        word_count=parsed_doc.word_count,
        has_tables=False,
        has_images=parsed_doc.has_images,
        metadata=parsed_doc.metadata,
    )
    return _chunk_semantic(text_only)


def _extract_keywords(text: str, max_keywords: int = 8) -> list[str]:
    """Very lightweight keyword extraction — top frequent non-stopword tokens."""
    stopwords = {
        "the", "a", "an", "and", "or", "but", "in", "on", "at", "to", "for",
        "of", "with", "by", "from", "is", "are", "was", "were", "be", "been",
        "that", "this", "it", "its", "as", "not", "no", "shall", "will", "may",
        "shall", "which", "who", "any", "all", "each", "such", "their", "has",
    }
    words = re.findall(r"\b[a-zA-Z]{4,}\b", text.lower())
    freq: dict[str, int] = {}
    for w in words:
        if w not in stopwords:
            freq[w] = freq.get(w, 0) + 1
    return [w for w, _ in sorted(freq.items(), key=lambda x: -x[1])[:max_keywords]]
