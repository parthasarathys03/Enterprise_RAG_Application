"""
Neo4j multi-PDF graph (Phase 4).

Graph model: ``(:Document {id, filename, doc_type})-[:MENTIONS {count}]->(:Entity {key, name, type})``.
Two documents are "connected" when they MENTION a shared Entity; retrieval uses
``related_documents`` to expand from a query's entities to other docs that mention them.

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
            auth=(settings.NEO4J_USER, settings.NEO4J_PASSWORD),
        )
        return _driver
    except Exception as exc:
        logger.warning("Neo4j driver init failed (%s) — graph features disabled", exc)
        _driver_failed = True
        return None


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
        with drv.session() as session:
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
        with drv.session() as session:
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
        with drv.session() as session:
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
