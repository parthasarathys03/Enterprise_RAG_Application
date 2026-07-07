"""
Neo4j multi-PDF graph (Phase 4 + Feature 1.3 GraphRAG).

Graph model (legacy):
    ``(:Document {id, filename, doc_type})-[:MENTIONS {count}]->(:Entity {key, name, type})``

Feature 1.3 additions:
    ``(:Chunk {id, pg_id, document_id, store, chunk_index, page_number,
               section_title, text_preview})``
    ``(:Document)-[:HAS_CHUNK]->(:Chunk)``
    ``(:Chunk)-[:MENTIONS {count}]->(:Entity)``
    ``(:Entity)-[:RELATES_TO {type, weight, description, doc_ids[]}]->(:Entity)``
    ``(:Community {id, level, title, summary, summary_embedding, version})``
    ``(:Entity)-[:IN_COMMUNITY]->(:Community)``

**Degradation is mandatory.** Neo4j is not always running here, so every public
call is wrapped: a disabled (``NEO4J_ENABLED=false``) or unreachable Neo4j makes
writes no-op and reads return ``[]`` — never an exception. Ingestion and query
then behave exactly as Phase 3.
"""
import logging

from app.config import settings
from app.services.entity_service import canonicalize

logger = logging.getLogger(__name__)

_driver = None          # cached neo4j.Driver once created
_driver_failed = False  # set True after a creation failure so we stop retrying
_schema_ensured = False  # True after ensure_schema() succeeds once


def _get_driver():
    """Lazy singleton. Returns a neo4j Driver, or None when graph is disabled or
    the driver can't be constructed (so callers degrade silently)."""
    global _driver, _driver_failed
    if not settings.NEO4J_ENABLED:
        return None
    if _driver is not None:
        return _driver
    if _driver_failed:
        return None
    try:
        from neo4j import GraphDatabase
        _driver = GraphDatabase.driver(
            settings.NEO4J_URI,
            auth=(settings.NEO4J_USERNAME, settings.NEO4J_PASSWORD),
        )
        return _driver
    except Exception as exc:
        logger.warning("Neo4j driver init failed (%s) — graph features disabled", exc)
        _driver_failed = True
        return None


def _session(drv):
    """Open a session, specifying database when NEO4J_DATABASE is set (required for Aura)."""
    if settings.NEO4J_DATABASE:
        return drv.session(database=settings.NEO4J_DATABASE)
    return drv.session()


def is_available() -> bool:
    """True only if the graph is enabled AND a live connection verifies."""
    drv = _get_driver()
    if drv is None:
        return False
    try:
        drv.verify_connectivity()
        return True
    except Exception as exc:
        logger.warning("Neo4j connectivity check failed: %s", exc)
        return False


def upsert_document(doc_id: str, filename: str, doc_type: str) -> None:
    """MERGE a Document node. No-op when graph is down."""
    drv = _get_driver()
    if drv is None or not doc_id:
        return
    try:
        with _session(drv) as session:
            session.run(
                "MERGE (d:Document {id: $id}) "
                "SET d.filename = $filename, d.doc_type = $doc_type",
                id=doc_id, filename=filename or "", doc_type=doc_type or "",
            )
    except Exception as exc:
        logger.warning("[%s] graph upsert_document failed (non-fatal): %s", doc_id, exc)


def upsert_entities(doc_id: str, entities: list[dict]) -> None:
    """MERGE Entity nodes (canonical key) and Document->MENTIONS->Entity edges.
    No-op when graph is down or there are no entities."""
    drv = _get_driver()
    if drv is None or not doc_id or not entities:
        return
    rows = []
    for e in entities:
        name = str(e.get("name", "")).strip()
        key = canonicalize(name)
        if not key:
            continue
        rows.append({"key": key, "name": name, "type": str(e.get("type", "misc")) or "misc"})
    if not rows:
        return
    try:
        with _session(drv) as session:
            session.run(
                """
                MERGE (d:Document {id: $doc_id})
                WITH d
                UNWIND $rows AS row
                MERGE (e:Entity {key: row.key})
                  ON CREATE SET e.name = row.name, e.type = row.type
                MERGE (d)-[m:MENTIONS]->(e)
                SET m.count = coalesce(m.count, 0) + 1
                """,
                doc_id=doc_id, rows=rows,
            )
    except Exception as exc:
        logger.warning("[%s] graph upsert_entities failed (non-fatal): %s", doc_id, exc)


def related_documents(entity_names: list[str], exclude_doc_id: str | None = None,
                      limit: int = 5) -> list[str]:
    """Document ids that MENTION any of `entity_names` (canonicalized), ranked by
    shared-mention weight. Excludes `exclude_doc_id`. Returns [] when graph is down."""
    drv = _get_driver()
    if drv is None or not entity_names:
        return []
    keys = []
    for n in entity_names:
        k = canonicalize(n)
        if k and k not in keys:
            keys.append(k)
    if not keys:
        return []
    try:
        with _session(drv) as session:
            result = session.run(
                """
                MATCH (e:Entity)<-[m:MENTIONS]-(d:Document)
                WHERE e.key IN $keys AND ($exclude IS NULL OR d.id <> $exclude)
                WITH d, sum(m.count) AS score
                RETURN d.id AS id
                ORDER BY score DESC
                LIMIT $limit
                """,
                keys=keys, exclude=exclude_doc_id, limit=limit,
            )
            return [record["id"] for record in result]
    except Exception as exc:
        logger.warning("graph related_documents failed (non-fatal): %s", exc)
        return []


def close() -> None:
    """Close the driver (worker/app shutdown)."""
    global _driver
    if _driver is not None:
        try:
            _driver.close()
        except Exception:
            pass
        _driver = None


# ── Feature 1.3 GraphRAG additions ───────────────────────────────────────────

def ensure_schema() -> None:
    """Idempotent: create constraints and indexes for GraphRAG node types.
    Called once after driver init (cached via _schema_ensured). No-op on failure."""
    global _schema_ensured
    if _schema_ensured:
        return
    drv = _get_driver()
    if drv is None:
        return
    try:
        with _session(drv) as session:
            # Entity uniqueness (already used by legacy upsert_entities)
            session.run(
                "CREATE CONSTRAINT entity_key_unique IF NOT EXISTS "
                "FOR (e:Entity) REQUIRE e.key IS UNIQUE"
            )
            # Document uniqueness (already used by legacy upsert_document)
            session.run(
                "CREATE CONSTRAINT document_id_unique IF NOT EXISTS "
                "FOR (d:Document) REQUIRE d.id IS UNIQUE"
            )
            # Chunk uniqueness
            session.run(
                "CREATE CONSTRAINT chunk_id_unique IF NOT EXISTS "
                "FOR (c:Chunk) REQUIRE c.id IS UNIQUE"
            )
            # Community uniqueness
            session.run(
                "CREATE CONSTRAINT community_id_unique IF NOT EXISTS "
                "FOR (com:Community) REQUIRE com.id IS UNIQUE"
            )
            # Index: Entity.community for community lookup
            session.run(
                "CREATE INDEX entity_community_idx IF NOT EXISTS "
                "FOR (e:Entity) ON (e.community)"
            )
        _schema_ensured = True
        logger.info("Neo4j GraphRAG schema ensured")
    except Exception as exc:
        logger.warning("ensure_schema failed (non-fatal): %s", exc)


def upsert_chunk_graph(
    document_id: str,
    store: str,
    chunk_index: int,
    pg_id: str,
    page_number,
    section_title,
    text_preview: str,
    entities: list[dict],
    relationships: list[dict],
) -> None:
    """Single transaction: upsert a Chunk node + entity/relationship edges.

    entities: [{"name", "key", "type", "description"}, ...]
    relationships: [{"source_key", "target_key", "type", "description"}, ...]

    Also updates doc-level (Document)-[:MENTIONS]->(Entity) so the legacy
    graph_expanded_chunks still works. No-op on failure.
    """
    drv = _get_driver()
    if drv is None or not document_id:
        return

    chunk_node_id = f"{document_id}:{store}:{chunk_index}"

    try:
        with _session(drv) as session:
            # 1. MERGE Chunk node + link Document → Chunk
            session.run(
                """
                MERGE (d:Document {id: $doc_id})
                MERGE (c:Chunk {id: $chunk_id})
                  ON CREATE SET
                    c.pg_id = $pg_id,
                    c.document_id = $doc_id,
                    c.store = $store,
                    c.chunk_index = $chunk_index,
                    c.page_number = $page_number,
                    c.section_title = $section_title,
                    c.text_preview = $text_preview
                  ON MATCH SET
                    c.pg_id = $pg_id,
                    c.page_number = $page_number,
                    c.section_title = $section_title,
                    c.text_preview = $text_preview
                MERGE (d)-[:HAS_CHUNK]->(c)
                """,
                doc_id=document_id,
                chunk_id=chunk_node_id,
                pg_id=pg_id or "",
                store=store or "",
                chunk_index=chunk_index,
                page_number=page_number,
                section_title=section_title or "",
                text_preview=(text_preview or "")[:200],
            )

            if not entities:
                return

            # 2. MERGE Entity nodes + Chunk -[MENTIONS]-> Entity + Doc -[MENTIONS]-> Entity
            entity_rows = [
                {
                    "key": e["key"],
                    "name": e["name"],
                    "type": e.get("type", "misc"),
                    "description": e.get("description", ""),
                }
                for e in entities if e.get("key")
            ]
            if entity_rows:
                session.run(
                    """
                    MATCH (d:Document {id: $doc_id})
                    MATCH (c:Chunk {id: $chunk_id})
                    UNWIND $rows AS row
                    MERGE (e:Entity {key: row.key})
                      ON CREATE SET
                        e.name = row.name,
                        e.type = row.type,
                        e.description = row.description
                    MERGE (c)-[cm:MENTIONS]->(e)
                      ON CREATE SET cm.count = 1
                      ON MATCH  SET cm.count = cm.count + 1
                    MERGE (d)-[dm:MENTIONS]->(e)
                      ON CREATE SET dm.count = 1
                      ON MATCH  SET dm.count = dm.count + 1
                    """,
                    doc_id=document_id,
                    chunk_id=chunk_node_id,
                    rows=entity_rows,
                )

            # 3. MERGE RELATES_TO edges between entity pairs
            if relationships:
                rel_rows = [
                    {
                        "src": r["source_key"],
                        "tgt": r["target_key"],
                        "type": r.get("type", "RELATES_TO"),
                        "description": r.get("description", ""),
                        "doc_id": document_id,
                    }
                    for r in relationships
                    if r.get("source_key") and r.get("target_key")
                ]
                if rel_rows:
                    session.run(
                        """
                        UNWIND $rows AS row
                        MATCH (src:Entity {key: row.src})
                        MATCH (tgt:Entity {key: row.tgt})
                        MERGE (src)-[r:RELATES_TO {type: row.type}]->(tgt)
                          ON CREATE SET
                            r.weight = 1,
                            r.description = row.description,
                            r.doc_ids = [row.doc_id]
                          ON MATCH SET
                            r.weight = r.weight + 1,
                            r.doc_ids = CASE
                              WHEN row.doc_id IN r.doc_ids THEN r.doc_ids
                              ELSE r.doc_ids + [row.doc_id]
                            END
                        """,
                        rows=rel_rows,
                    )

    except Exception as exc:
        logger.warning(
            "[%s] upsert_chunk_graph failed (non-fatal): %s", document_id, exc
        )


def fetch_entity_graph() -> tuple[list, list]:
    """Fetch all Entity nodes and RELATES_TO edges for Python-side clustering.

    Returns:
        nodes: list of entity keys (str)
        edges: list of (src_key, tgt_key, weight) tuples

    Returns ([], []) when graph is down.
    """
    drv = _get_driver()
    if drv is None:
        return [], []
    try:
        nodes: list[str] = []
        edges: list[tuple] = []
        with _session(drv) as session:
            # All entity keys
            result = session.run("MATCH (e:Entity) RETURN e.key AS key")
            for record in result:
                key = record["key"]
                if key:
                    nodes.append(key)

            # All RELATES_TO edges with weight
            result = session.run(
                """
                MATCH (a:Entity)-[r:RELATES_TO]->(b:Entity)
                RETURN a.key AS src, b.key AS tgt, r.weight AS weight
                """
            )
            for record in result:
                src = record["src"]
                tgt = record["tgt"]
                w = record["weight"] or 1
                if src and tgt:
                    edges.append((src, tgt, float(w)))

        return nodes, edges
    except Exception as exc:
        logger.warning("fetch_entity_graph failed (non-fatal): %s", exc)
        return [], []


def write_communities(
    assignments: dict,
    summaries: dict,
    version: int,
) -> None:
    """Write Community nodes and Entity-[:IN_COMMUNITY]->Community edges.

    assignments: {entity_key: community_id (int)}
    summaries: {community_id: {"title": str, "summary": str, "embedding": list|None}}
    version: monotonically increasing int for atomic swap

    After writing, deletes Community nodes from prior versions. No-op on failure.
    """
    drv = _get_driver()
    if drv is None or not assignments:
        return

    try:
        with _session(drv) as session:
            # Collect unique community ids
            community_ids = set(assignments.values())

            # Upsert Community nodes
            for cid in community_ids:
                info = summaries.get(cid) or summaries.get(str(cid)) or {}
                title = info.get("title", f"Community {cid}")
                summary = info.get("summary", "")
                emb = info.get("embedding")  # list[float] or None

                session.run(
                    """
                    MERGE (com:Community {id: $id})
                    SET com.level = 0,
                        com.title = $title,
                        com.summary = $summary,
                        com.version = $version
                    """,
                    id=str(cid),
                    title=title,
                    summary=summary,
                    version=version,
                )
                if emb is not None:
                    # Store embedding as a property (list of floats)
                    session.run(
                        """
                        MATCH (com:Community {id: $id})
                        SET com.summary_embedding = $emb
                        """,
                        id=str(cid),
                        emb=emb,
                    )

            # Link entities to communities
            assignment_rows = [
                {"entity_key": k, "community_id": str(v)}
                for k, v in assignments.items()
            ]
            session.run(
                """
                UNWIND $rows AS row
                MATCH (e:Entity {key: row.entity_key})
                MATCH (com:Community {id: row.community_id})
                MERGE (e)-[:IN_COMMUNITY]->(com)
                """,
                rows=assignment_rows,
            )

            # Delete old-version Community nodes (atomic-ish swap)
            session.run(
                """
                MATCH (com:Community)
                WHERE com.version < $version
                DETACH DELETE com
                """,
                version=version,
            )

        logger.info(
            "write_communities: %d communities, %d entity assignments (version=%d)",
            len(community_ids), len(assignments), version,
        )
    except Exception as exc:
        logger.warning("write_communities failed (non-fatal): %s", exc)


def local_neighborhood(
    entity_keys: list[str],
    hops: int = 2,
    limit: int = 40,
) -> list[dict]:
    """Return chunks that MENTION seed entities + N-hop RELATES_TO neighbours.

    Supports up to 3 hops. Returns list of {pg_id, document_id, store, score,
    hop_distance} where score = 1/(1+hop_distance) — closer chunks score higher.
    Returns [] on failure.
    """
    drv = _get_driver()
    if drv is None or not entity_keys:
        return []
    try:
        results: list[dict] = []
        seen_pg_ids: set[str] = set()

        with _session(drv) as session:
            # Hop 0: seed entity chunks
            result = session.run(
                """
                MATCH (e:Entity)<-[:MENTIONS]-(c:Chunk)
                WHERE e.key IN $keys
                RETURN c.pg_id AS pg_id, c.document_id AS document_id,
                       c.store AS store, 0 AS hop_distance
                LIMIT $limit
                """,
                keys=entity_keys,
                limit=limit,
            )
            for record in result:
                pg_id = record["pg_id"]
                if not pg_id or pg_id in seen_pg_ids:
                    continue
                seen_pg_ids.add(pg_id)
                results.append({
                    "pg_id": pg_id,
                    "document_id": record["document_id"],
                    "store": record["store"],
                    "score": 1.0,
                    "hop_distance": 0,
                })

            # Hops 1..N: traverse RELATES_TO edges to neighbour entities
            for hop in range(1, min(hops, 3) + 1):
                rel_pattern = "-[:RELATES_TO]-" * hop
                cypher = f"""
                MATCH (e:Entity){rel_pattern}(neighbour:Entity)<-[:MENTIONS]-(c:Chunk)
                WHERE e.key IN $keys
                RETURN c.pg_id AS pg_id, c.document_id AS document_id,
                       c.store AS store, {hop} AS hop_distance
                LIMIT $limit
                """
                result = session.run(cypher, keys=entity_keys, limit=limit)
                hop_score = 1.0 / (1.0 + hop)
                for record in result:
                    pg_id = record["pg_id"]
                    if not pg_id or pg_id in seen_pg_ids:
                        continue
                    seen_pg_ids.add(pg_id)
                    results.append({
                        "pg_id": pg_id,
                        "document_id": record["document_id"],
                        "store": record["store"],
                        "score": hop_score,
                        "hop_distance": hop,
                    })

        results.sort(key=lambda x: x["score"], reverse=True)
        return results[:limit]

    except Exception as exc:
        logger.warning("local_neighborhood failed (non-fatal): %s", exc)
        return []


def top_communities(limit: int = 10) -> list[dict]:
    """Return top communities ordered by summary length (size proxy).

    Returns list of {id, title, summary, summary_embedding}. Returns [] on failure.
    """
    drv = _get_driver()
    if drv is None:
        return []
    try:
        with _session(drv) as session:
            result = session.run(
                """
                MATCH (com:Community)
                RETURN com.id AS id, com.title AS title, com.summary AS summary,
                       com.summary_embedding AS embedding
                ORDER BY size(com.summary) DESC
                LIMIT $limit
                """,
                limit=limit,
            )
            out = []
            for record in result:
                out.append({
                    "id": record["id"],
                    "title": record["title"] or "",
                    "summary": record["summary"] or "",
                    "summary_embedding": record["embedding"],
                })
            return out
    except Exception as exc:
        logger.warning("top_communities failed (non-fatal): %s", exc)
        return []


def communities_by_embedding(query_emb: list, limit: int = 8) -> list[dict]:
    """Return communities closest to query_emb by cosine similarity.

    Falls back to top_communities if no embeddings stored. Returns [] on failure.
    """
    drv = _get_driver()
    if drv is None:
        return []
    try:
        with _session(drv) as session:
            result = session.run(
                """
                MATCH (com:Community)
                WHERE com.summary_embedding IS NOT NULL
                RETURN com.id AS id, com.title AS title, com.summary AS summary,
                       com.summary_embedding AS embedding
                LIMIT 50
                """
            )
            records = [
                {
                    "id": r["id"],
                    "title": r["title"] or "",
                    "summary": r["summary"] or "",
                    "embedding": r["embedding"],
                }
                for r in result
            ]

        if not records:
            # No embeddings stored — fall back to top_communities
            return top_communities(limit)

        # Score by dot product (both normalized)
        import math
        def _dot(a, b):
            return sum(x * y for x, y in zip(a, b))

        qn = math.sqrt(sum(x * x for x in query_emb)) or 1.0
        q_unit = [x / qn for x in query_emb]

        scored = []
        for rec in records:
            emb = rec["embedding"]
            if not emb:
                scored.append((0.0, rec))
                continue
            en = math.sqrt(sum(x * x for x in emb)) or 1.0
            e_unit = [x / en for x in emb]
            sim = _dot(q_unit, e_unit)
            scored.append((sim, rec))

        scored.sort(key=lambda x: x[0], reverse=True)
        return [r for _, r in scored[:limit]]

    except Exception as exc:
        logger.warning("communities_by_embedding failed (non-fatal): %s", exc)
        return []


def clear_document_graph(document_id: str) -> None:
    """Detach-delete all Chunk nodes for this document.

    Also decrements RELATES_TO weights from this doc's relationships.
    Used before re-ingestion. No-op on failure.
    """
    drv = _get_driver()
    if drv is None or not document_id:
        return
    try:
        with _session(drv) as session:
            # Decrement RELATES_TO weight for edges sourced from this doc
            session.run(
                """
                MATCH (a:Entity)-[r:RELATES_TO]->(b:Entity)
                WHERE $doc_id IN r.doc_ids
                SET r.doc_ids = [x IN r.doc_ids WHERE x <> $doc_id],
                    r.weight = CASE WHEN r.weight > 1 THEN r.weight - 1 ELSE 1 END
                """,
                doc_id=document_id,
            )
            # Detach-delete Chunk nodes for this document
            session.run(
                """
                MATCH (c:Chunk {document_id: $doc_id})
                DETACH DELETE c
                """,
                doc_id=document_id,
            )
        logger.debug("[%s] clear_document_graph done", document_id)
    except Exception as exc:
        logger.warning("[%s] clear_document_graph failed (non-fatal): %s", document_id, exc)


def get_graph_stats() -> dict:
    """Return counts of Entity, Chunk, Document, and Community nodes.
    Used by the /graph/status endpoint. Returns zeroed dict on failure.
    """
    drv = _get_driver()
    if drv is None:
        return {"entities": 0, "chunks": 0, "documents": 0, "communities": 0, "relationships": 0}
    try:
        with _session(drv) as session:
            counts = {}
            for label in ["Entity", "Chunk", "Document", "Community"]:
                result = session.run(f"MATCH (n:{label}) RETURN count(n) AS cnt")
                record = result.single()
                counts[label.lower() + "s"] = record["cnt"] if record else 0
            # Count RELATES_TO edges
            result = session.run("MATCH ()-[r:RELATES_TO]->() RETURN count(r) AS cnt")
            record = result.single()
            counts["relationships"] = record["cnt"] if record else 0
        return counts
    except Exception as exc:
        logger.warning("get_graph_stats failed (non-fatal): %s", exc)
        return {"entities": 0, "chunks": 0, "documents": 0, "communities": 0, "relationships": 0}


def list_entities(limit: int = 50, offset: int = 0) -> list[dict]:
    """Return a page of Entity nodes for graph inspection.
    Returns [] on failure.
    """
    drv = _get_driver()
    if drv is None:
        return []
    try:
        with _session(drv) as session:
            result = session.run(
                """
                MATCH (e:Entity)
                OPTIONAL MATCH (e)<-[:MENTIONS]-(d:Document)
                WITH e, count(DISTINCT d) AS doc_count
                RETURN e.key AS key, e.name AS name, e.type AS type,
                       e.description AS description, doc_count
                ORDER BY doc_count DESC, e.key
                SKIP $offset LIMIT $limit
                """,
                limit=limit, offset=offset,
            )
            return [
                {
                    "key": r["key"],
                    "name": r["name"],
                    "type": r["type"],
                    "description": r["description"] or "",
                    "doc_count": r["doc_count"],
                }
                for r in result
            ]
    except Exception as exc:
        logger.warning("list_entities failed (non-fatal): %s", exc)
        return []
