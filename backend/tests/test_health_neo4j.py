from unittest.mock import patch

import app.api.routes.health as health
from app.config import settings


# ── config defaults ──────────────────────────────────────────────────

def test_neo4j_config_defaults_safe():
    # Disabled by default so nothing breaks until opted in.
    assert settings.NEO4J_ENABLED is False
    assert settings.NEO4J_URI.startswith("bolt://")
    assert settings.NEO4J_USER == "neo4j"


# ── health mapping ───────────────────────────────────────────────────

def test_check_neo4j_disabled():
    with patch.object(health.settings, "NEO4J_ENABLED", False):
        assert health._check_neo4j() == "disabled"


def test_check_neo4j_ok_when_available():
    with patch.object(health.settings, "NEO4J_ENABLED", True), \
         patch("app.services.graph_service.is_available", return_value=True):
        assert health._check_neo4j() == "ok"


def test_check_neo4j_unreachable_when_not_available():
    with patch.object(health.settings, "NEO4J_ENABLED", True), \
         patch("app.services.graph_service.is_available", return_value=False):
        assert health._check_neo4j() == "unreachable"


def test_check_neo4j_unreachable_when_is_available_raises():
    with patch.object(health.settings, "NEO4J_ENABLED", True), \
         patch("app.services.graph_service.is_available", side_effect=RuntimeError("boom")):
        assert health._check_neo4j() == "unreachable"
