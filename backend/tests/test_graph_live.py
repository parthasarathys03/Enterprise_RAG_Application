"""
Gated live verification for the Phase 4 Neo4j graph (P4T6).

Skipped unless a real Neo4j is reachable (NEO4J_ENABLED=true + connectable),
because the rest of the suite must run with no Docker/Neo4j present. Run it
manually with the stack up:

    docker-compose up -d neo4j
    NEO4J_ENABLED=true pytest tests/test_graph_live.py -v -m slow

It proves the acceptance criterion: two documents sharing an entity become
connected, and `related_documents` surfaces the neighbour.
"""
import pytest

from app.config import settings
from app.services import graph_service

pytestmark = pytest.mark.slow


def _neo4j_up() -> bool:
    return settings.NEO4J_ENABLED and graph_service.is_available()


@pytest.mark.skipif(not _neo4j_up(), reason="needs a reachable Neo4j (Docker stack up)")
def test_shared_entity_connects_two_documents():
    docA, docB = "live-test-docA", "live-test-docB"
    shared = [{"name": "Acme Holdings", "type": "org"}]

    graph_service.upsert_document(docA, "A.pdf", "legal")
    graph_service.upsert_document(docB, "B.pdf", "policy")
    graph_service.upsert_entities(docA, shared)
    graph_service.upsert_entities(docB, shared + [{"name": "Globex", "type": "org"}])

    # From docA's perspective, querying the shared entity finds docB (its neighbour).
    related = graph_service.related_documents(["Acme Holdings"], exclude_doc_id=docA, limit=5)
    assert docB in related
    assert docA not in related
