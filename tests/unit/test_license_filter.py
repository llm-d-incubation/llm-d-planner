"""Tests for filtering recommendations by model license (#202)."""

import os
from unittest.mock import MagicMock

import pytest
from fastapi.testclient import TestClient

from planner.api.app import create_app
from planner.knowledge_base.model_catalog import ModelInfo
from planner.recommendation.analyzer import Analyzer
from planner.recommendation.config_finder import ConfigFinder
from planner.shared.schemas import (
    ConfigurationScores,
    DeploymentIntent,
    DeploymentRecommendation,
    SLOTargets,
    TrafficProfile,
)
from planner.shared.utils import license_allowed, normalize_license
from quality_scoring.engine import ScoringEngine
from quality_scoring.models import MatchType, ModelScorecard

from .test_config_finder_quality_scorer import _make_bench
from .test_generate_recommendations import _make_spec_payload


def _intent() -> DeploymentIntent:
    return DeploymentIntent(use_case="chatbot_conversational", user_count=100)


def _traffic() -> TrafficProfile:
    return TrafficProfile(prompt_tokens=512, output_tokens=256, expected_qps=5.0)


def _slo() -> SLOTargets:
    return SLOTargets(ttft_target_ms=200, itl_target_ms=50, e2e_target_ms=7000)


def _rec(model_id: str, license_name: str | None, quality: float = 50.0):
    return DeploymentRecommendation(
        intent=_intent(),
        traffic_profile=_traffic(),
        slo_targets=_slo(),
        model_id=model_id,
        model_name=model_id,
        model_uri=None,
        model_license=license_name,
        cost_per_month_usd=1000.0,
        meets_slo=True,
        reasoning="test",
        scores=ConfigurationScores(
            quality_score=quality,
            price_score=50,
            latency_score=50,
            balanced_score=50.0,
            slo_status="compliant",
        ),
    )


def _catalog_model(model_id: str, license_name: str) -> ModelInfo:
    return ModelInfo(
        {
            "model_id": model_id,
            "name": model_id,
            "provider": "test",
            "family": "test",
            "size_parameters": "8B",
            "context_length": 8192,
            "supported_tasks": ["chat"],
            "domain_specialization": ["general"],
            "license": license_name,
            "license_type": "permissive",
            "min_gpu_memory_gb": 16,
            "recommended_for": [],
            "approval_status": "approved",
        }
    )


def _models(ranked: dict[str, list[DeploymentRecommendation]]) -> set[str]:
    return {r.model_id for recs in ranked.values() for r in recs if r.model_id}


@pytest.mark.unit
class TestNormalizeLicense:
    @pytest.mark.parametrize(
        ("a", "b"),
        [
            ("Apache 2.0", "Apache-2.0"),
            ("apache_2.0", "APACHE 2.0"),
            ("Gemma License", "Gemma"),
            ("Llama 3.1 Community License", "llama 3.1 community"),
            ("  MIT ", "mit"),
        ],
    )
    def test_spellings_of_one_license_match(self, a, b):
        assert normalize_license(a) == normalize_license(b)

    def test_different_licenses_do_not_match(self):
        assert normalize_license("Apache 2.0") != normalize_license("MIT")
        assert normalize_license("Llama 3.1 Community") != normalize_license("Llama 3.3 Community")

    @pytest.mark.parametrize("name", [None, "", "Unknown", "other", " - ", 2.0])
    def test_unknown_licenses(self, name):
        assert normalize_license(name) is None


@pytest.mark.unit
class TestLicenseAllowed:
    def test_no_filter_allows_everything(self):
        assert license_allowed("Proprietary")
        assert license_allowed(None)

    def test_allow_list(self):
        assert license_allowed("Apache-2.0", allowed_licenses=["Apache 2.0", "MIT"])
        assert not license_allowed("Proprietary", allowed_licenses=["Apache 2.0", "MIT"])

    def test_allow_list_rejects_unknown_license(self):
        assert not license_allowed(None, allowed_licenses=["Apache 2.0"])
        assert not license_allowed("Unknown", allowed_licenses=["Apache 2.0"])

    def test_exclude_list(self):
        assert not license_allowed("Proprietary", excluded_licenses=["proprietary"])
        assert license_allowed("MIT", excluded_licenses=["Proprietary"])

    def test_exclude_list_keeps_unknown_license(self):
        assert license_allowed(None, excluded_licenses=["Proprietary"])

    def test_exclude_wins_over_allow(self):
        assert not license_allowed("MIT", allowed_licenses=["MIT"], excluded_licenses=["MIT"])


@pytest.mark.unit
class TestAnalyzerLicenseFilter:
    configs = [
        _rec("apache-model", "Apache 2.0"),
        _rec("mit-model", "MIT"),
        _rec("closed-model", "Proprietary"),
        _rec("unknown-model", None),
    ]

    def test_without_filter_all_models_are_ranked(self):
        ranked = Analyzer().generate_ranked_lists(self.configs)
        assert _models(ranked) == {"apache-model", "mit-model", "closed-model", "unknown-model"}

    def test_allowed_licenses(self):
        ranked = Analyzer().generate_ranked_lists(
            self.configs, allowed_licenses=["apache-2.0", "MIT"]
        )
        assert _models(ranked) == {"apache-model", "mit-model"}

    def test_excluded_licenses(self):
        ranked = Analyzer().generate_ranked_lists(self.configs, excluded_licenses=["Proprietary"])
        assert _models(ranked) == {"apache-model", "mit-model", "unknown-model"}

    def test_preferred_models_are_not_exempt(self):
        """Preferred models skip the quality floor, but not the license filter."""
        ranked = Analyzer().generate_ranked_lists(
            [_rec("closed-model", "Proprietary", quality=10)],
            min_quality=50,
            preferred_models=["closed-model"],
            allowed_licenses=["Apache 2.0"],
        )
        assert _models(ranked) == set()


@pytest.mark.unit
class TestEngineArenaLicense:
    def _rows(self) -> list[dict]:
        rows = []
        for name, license_name in (("Alpha", "Apache 2.0"), ("Beta", None)):
            row = {
                "model_name": name,
                "category": "overall",
                "rating": 1400,
                "rating_lower": 1390,
                "rating_upper": 1410,
            }
            if license_name:
                row["license"] = license_name
            rows.append(row)
        return rows

    def test_scorecard_carries_arena_license(self):
        engine = ScoringEngine(arena_rows=self._rows(), aa_models=[], categories=["overall"])
        alpha = engine.get_scores("Alpha")
        beta = engine.get_scores("Beta")
        assert alpha is not None and alpha.arena_license == "Apache 2.0"
        assert beta is not None and beta.arena_license is None


@pytest.mark.unit
class TestConfigFinderModelLicense:
    def _finder(self, catalog_models, arena_license, match_type=MatchType.EXACT):
        source = MagicMock()
        source.find_configurations_meeting_slo.return_value = [
            _make_bench(model="org/model-a"),
        ]
        catalog = MagicMock()
        catalog.get_all_models.return_value = catalog_models
        catalog.calculate_gpu_cost.return_value = 2.70
        engine = MagicMock()
        engine.get_scores.return_value = ModelScorecard(
            model_name="org/model-a",
            arena_name="model-a",
            aa_name=None,
            arena_match_type=match_type,
            arena_license=arena_license,
        )
        return ConfigFinder(
            benchmark_repo=source, catalog=catalog, engine=engine, quality_weights={}
        )

    def _license(self, finder):
        results, _ = finder.plan_all_capacities(
            traffic_profile=_traffic(), slo_targets=_slo(), intent=_intent()
        )
        assert len(results) == 1
        return results[0].model_license

    def test_catalog_license_wins(self):
        finder = self._finder([_catalog_model("org/model-a", "MIT")], "Proprietary")
        assert self._license(finder) == "MIT"

    def test_arena_license_when_model_not_in_catalog(self):
        assert self._license(self._finder([], "Apache-2.0")) == "Apache-2.0"

    def test_arena_license_when_catalog_license_is_unknown(self):
        finder = self._finder([_catalog_model("org/model-a", "Unknown")], "Apache 2.0")
        assert self._license(finder) == "Apache 2.0"

    def test_no_license_known(self):
        assert self._license(self._finder([], None)) is None

    def test_arena_license_from_equivalent_match(self):
        finder = self._finder([], "MIT", match_type=MatchType.EQUIVALENT)
        assert self._license(finder) == "MIT"

    @pytest.mark.parametrize("match_type", [MatchType.FUZZY, MatchType.NONE, None])
    def test_arena_license_ignored_for_inexact_match(self, match_type):
        # A fuzzy match can be a different model (a Llama-derived distill
        # matching "deepseek-r1" and its MIT license), so its license is unknown.
        assert self._license(self._finder([], "MIT", match_type=match_type)) is None


@pytest.fixture
def client(test_db_path):
    os.environ["PLANNER_DB_PATH"] = test_db_path
    try:
        with TestClient(create_app()) as test_client:
            yield test_client
    finally:
        os.environ.pop("PLANNER_DB_PATH", None)


def _recommended(data: dict) -> set[tuple[str, str | None]]:
    keys = ("balanced", "best_quality", "lowest_cost", "lowest_latency")
    return {(r["model_id"], r["model_license"]) for k in keys for r in data[k]}


@pytest.mark.unit
class TestGenerateRecommendationsLicenseFilter:
    def _post(self, client, **filters):
        response = client.post(
            "/api/v1/generate-recommendations",
            json={"specification": _make_spec_payload(), **filters},
        )
        assert response.status_code == 200
        return response.json()

    def test_recommendations_report_license(self, client):
        recs = _recommended(self._post(client))
        assert recs
        assert all(license_name for _, license_name in recs)

    def test_allowed_licenses(self, client):
        data = self._post(client, allowed_licenses=["apache-2.0"])
        recs = _recommended(data)
        assert recs
        assert {normalize_license(lic) for _, lic in recs} == {"apache 2.0"}
        assert data["allowed_licenses"] == ["apache-2.0"]

    def test_excluded_licenses(self, client):
        everything = _recommended(self._post(client))
        data = self._post(client, excluded_licenses=["Apache 2.0"])
        recs = _recommended(data)
        assert recs
        assert recs == {r for r in everything if normalize_license(r[1]) != "apache 2.0"}
        assert data["excluded_licenses"] == ["Apache 2.0"]

    def test_no_match_warns(self, client):
        data = self._post(client, allowed_licenses=["Proprietary"])
        assert _recommended(data) == set()
        assert data["configs_after_filters"] == 0
        assert any("license filter" in w for w in data["warnings"])
