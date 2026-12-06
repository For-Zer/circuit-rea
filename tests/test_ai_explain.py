"""Tests for the evidence-backed explanation.

The point of this module is that a model cannot smuggle a claim in without evidence, so the tests
concentrate on that gate: valid claims survive, invented designators/pins/nets are dropped and
reported, and a model that proves nothing falls back to the deterministic explanation.

A mock adapter stands in for ``eda_core.eval.LlmAdapter``; the real class needs a configured model and
an API key, neither of which belongs in a test.
"""

from __future__ import annotations

import json
from pathlib import Path
from types import SimpleNamespace

import pytest

from circuit_rea.ai_explain import (
    CLAIM_SCHEMA,
    Explanation,
    generate_explanation,
    net_modules,
    validate_explanation,
    write_explanation,
)
from circuit_rea.ingest import discover_package
from circuit_rea.reconstruct import PhysicalNetlist, reconstruct_from_package

QUICKSTART = Path("tests/data/quickstart_export")


@pytest.fixture(scope="module")
def quickstart_netlist() -> PhysicalNetlist:
    if not QUICKSTART.exists():
        pytest.skip("quickstart_export fixture is missing")
    package = discover_package(str(QUICKSTART), keep_temp=True)
    try:
        result = reconstruct_from_package(
            package, tolerance_mm=0.5, build_geometry=True, probe_mode="cross_check"
        )
        return result.netlist
    finally:
        package.close()


def _mock_adapter(payload: object) -> SimpleNamespace:
    """An adapter whose ``complete`` returns an ``LlmResponse``-shaped object."""
    return SimpleNamespace(
        complete=lambda system, user, response_schema=None: SimpleNamespace(
            parsed=payload, text=json.dumps(payload) if isinstance(payload, dict) else ""
        )
    )


# ---------------------------------------------------------------------------
# Deterministic path
# ---------------------------------------------------------------------------


class TestHeuristicExplanation:
    def test_it_runs_without_a_model(self, quickstart_netlist: PhysicalNetlist) -> None:
        explanation = generate_explanation(quickstart_netlist)
        assert explanation.source == "heuristic"
        assert explanation.modules
        assert explanation.net_names

    def test_every_component_is_covered_exactly_once(
        self, quickstart_netlist: PhysicalNetlist
    ) -> None:
        explanation = generate_explanation(quickstart_netlist)
        covered = [
            designator
            for module in explanation.modules
            for designator in module["designators"]
        ]
        assert sorted(covered) == sorted(c.designator for c in quickstart_netlist.components)
        assert len(covered) == len(set(covered))

    def test_every_net_is_named(self, quickstart_netlist: PhysicalNetlist) -> None:
        explanation = generate_explanation(quickstart_netlist)
        graph = quickstart_netlist.to_netlist_graph()
        assert {entry["net"] for entry in explanation.net_names} == set(graph.nets)

    def test_every_net_name_carries_evidence(self, quickstart_netlist: PhysicalNetlist) -> None:
        explanation = generate_explanation(quickstart_netlist)
        for entry in explanation.net_names:
            assert entry["evidence_pins"], entry
            assert entry["evidence_nets"], entry

    def test_every_module_carries_evidence(self, quickstart_netlist: PhysicalNetlist) -> None:
        explanation = generate_explanation(quickstart_netlist)
        for module in explanation.modules:
            assert module["evidence_pins"], module["name"]
            assert module["evidence_nets"], module["name"]

    def test_heuristic_evidence_all_validates(self, quickstart_netlist: PhysicalNetlist) -> None:
        """The offline path must pass its own gate — it is not exempt from the rule."""
        explanation = generate_explanation(quickstart_netlist)
        _modules, _nets, report = validate_explanation(explanation.to_dict(), quickstart_netlist)
        assert report["dropped"]["modules"] == []
        assert report["dropped"]["net_names"] == []

    def test_module_grouping_is_deterministic(self, quickstart_netlist: PhysicalNetlist) -> None:
        first = net_modules(quickstart_netlist)
        second = net_modules(quickstart_netlist)
        assert first == second

    def test_the_summary_states_the_counts(self, quickstart_netlist: PhysicalNetlist) -> None:
        explanation = generate_explanation(quickstart_netlist)
        assert str(len(quickstart_netlist.components)) in explanation.summary
        assert str(len(quickstart_netlist.to_netlist_graph().nets)) in explanation.summary


# ---------------------------------------------------------------------------
# The anti-hallucination gate
# ---------------------------------------------------------------------------


class TestEvidenceValidation:
    def test_a_claim_citing_an_invented_designator_is_dropped(
        self, quickstart_netlist: PhysicalNetlist
    ) -> None:
        """The whole point: a component that does not exist cannot be grouped."""
        payload = {
            "summary": "test",
            "modules": [
                {
                    "name": "ghost",
                    "designators": ["ZZ99"],
                    "evidence_pins": ["ZZ99.1"],
                    "evidence_nets": ["NET_0"],
                }
            ],
            "net_names": [],
        }
        modules, _nets, report = validate_explanation(payload, quickstart_netlist)
        assert modules == []
        assert report["dropped"]["modules"]
        assert "ZZ99" in report["dropped"]["modules"][0]["reason"]

    def test_a_claim_citing_an_invented_net_is_dropped(
        self, quickstart_netlist: PhysicalNetlist
    ) -> None:
        payload = {
            "summary": "test",
            "modules": [],
            "net_names": [
                {
                    "net": "NOT_A_REAL_NET",
                    "name": "MADE_UP",
                    "evidence_pins": ["C1.1"],
                    "evidence_nets": ["NOT_A_REAL_NET"],
                }
            ],
        }
        _modules, nets, report = validate_explanation(payload, quickstart_netlist)
        assert nets == []
        assert report["dropped"]["net_names"]

    def test_a_valid_claim_survives(self, quickstart_netlist: PhysicalNetlist) -> None:
        real = next(iter(quickstart_netlist.to_netlist_graph().nets))
        members = sorted(str(pin) for pin in quickstart_netlist.to_netlist_graph().nets[real])
        payload = {
            "summary": "test",
            "modules": [
                {
                    "name": "real_module",
                    "role": "test",
                    "designators": [members[0].split(".")[0]],
                    "evidence_pins": members[:2],
                    "evidence_nets": [real],
                }
            ],
            "net_names": [
                {
                    "net": real,
                    "name": "REAL_NET",
                    "rationale": "test",
                    "evidence_pins": members[:2],
                    "evidence_nets": [real],
                }
            ],
        }
        modules, nets, report = validate_explanation(payload, quickstart_netlist)
        assert len(modules) == 1
        assert len(nets) == 1
        assert report["dropped"]["modules"] == []
        assert report["dropped"]["net_names"] == []

    def test_evidence_pins_must_belong_to_the_claimed_parts(
        self, quickstart_netlist: PhysicalNetlist
    ) -> None:
        """Citing a real pin of an *unrelated* part does not support a grouping."""
        graph = quickstart_netlist.to_netlist_graph()
        foreign = next(
            pin for pin in graph.pin_to_net if pin.designator not in ("C1",)
        )
        payload = {
            "summary": "test",
            "modules": [
                {
                    "name": "wrong_evidence",
                    "designators": ["C1"],
                    "evidence_pins": [str(foreign)],
                    "evidence_nets": [graph.pin_to_net[foreign]],
                }
            ],
            "net_names": [],
        }
        modules, _nets, report = validate_explanation(payload, quickstart_netlist)
        assert modules == []
        assert "belongs" in report["dropped"]["modules"][0]["reason"]

    def test_a_claim_without_any_evidence_is_dropped(
        self, quickstart_netlist: PhysicalNetlist
    ) -> None:
        payload = {
            "summary": "test",
            "modules": [
                {"name": "bare", "designators": ["C1"], "evidence_pins": [], "evidence_nets": []}
            ],
            "net_names": [],
        }
        modules, _nets, report = validate_explanation(payload, quickstart_netlist)
        assert modules == []
        assert report["dropped"]["modules"]

    def test_the_schema_requires_evidence(self) -> None:
        """A model that cannot produce evidence cannot satisfy the schema at all."""
        module_schema = CLAIM_SCHEMA["properties"]["modules"]["items"]
        assert "evidence_pins" in module_schema["required"]
        assert "evidence_nets" in module_schema["required"]
        net_schema = CLAIM_SCHEMA["properties"]["net_names"]["items"]
        assert "evidence_pins" in net_schema["required"]
        assert "evidence_nets" in net_schema["required"]


# ---------------------------------------------------------------------------
# Model path
# ---------------------------------------------------------------------------


class TestModelPath:
    def test_a_clean_model_answer_is_used(self, quickstart_netlist: PhysicalNetlist) -> None:
        graph = quickstart_netlist.to_netlist_graph()
        net = next(iter(graph.nets))
        members = sorted(str(pin) for pin in graph.nets[net])
        payload = {
            "summary": "model summary",
            "modules": [
                {
                    "name": "model_module",
                    "role": "model role",
                    "designators": [members[0].split(".")[0]],
                    "evidence_pins": members[:2],
                    "evidence_nets": [net],
                }
            ],
            "net_names": [
                {
                    "net": net,
                    "name": "VCC_5V",
                    "rationale": "supply",
                    "evidence_pins": members[:2],
                    "evidence_nets": [net],
                }
            ],
        }
        explanation = generate_explanation(quickstart_netlist, adapter=_mock_adapter(payload))
        assert explanation.source == "model"
        assert explanation.summary == "model summary"
        assert explanation.net_names[0]["name"] == "VCC_5V"

    def test_a_hallucinating_model_loses_the_bad_claims(
        self, quickstart_netlist: PhysicalNetlist
    ) -> None:
        graph = quickstart_netlist.to_netlist_graph()
        net = next(iter(graph.nets))
        members = sorted(str(pin) for pin in graph.nets[net])
        payload = {
            "summary": "mixed",
            "modules": [
                {
                    "name": "good",
                    "designators": [members[0].split(".")[0]],
                    "evidence_pins": members[:2],
                    "evidence_nets": [net],
                },
                {
                    "name": "hallucinated",
                    "designators": ["ZZ99"],
                    "evidence_pins": ["ZZ99.1"],
                    "evidence_nets": ["NET_NOPE"],
                },
            ],
            "net_names": [],
        }
        explanation = generate_explanation(quickstart_netlist, adapter=_mock_adapter(payload))
        assert explanation.source == "model"
        assert [module["name"] for module in explanation.modules] == ["good"]
        assert len(explanation.validation["dropped"]["modules"]) == 1
        assert explanation.warnings, "a dropped claim must be reported, not silently removed"

    def test_a_model_that_proves_nothing_falls_back_to_the_heuristic(
        self, quickstart_netlist: PhysicalNetlist
    ) -> None:
        payload = {
            "summary": "all fake",
            "modules": [
                {
                    "name": "fake",
                    "designators": ["ZZ99"],
                    "evidence_pins": ["ZZ99.1"],
                    "evidence_nets": ["NET_NOPE"],
                }
            ],
            "net_names": [],
        }
        explanation = generate_explanation(quickstart_netlist, adapter=_mock_adapter(payload))
        assert explanation.source == "heuristic"
        assert any("proved no claim" in warning for warning in explanation.warnings)

    def test_a_model_failure_does_not_lose_the_analysis(
        self, quickstart_netlist: PhysicalNetlist
    ) -> None:
        def explode(system, user, response_schema=None):  # noqa: ANN001, ANN202
            raise RuntimeError("endpoint unreachable")

        explanation = generate_explanation(
            quickstart_netlist, adapter=SimpleNamespace(complete=explode)
        )
        assert explanation.source == "heuristic"
        assert any("model call failed" in warning for warning in explanation.warnings)
        assert explanation.modules

    def test_a_non_json_answer_falls_back(self, quickstart_netlist: PhysicalNetlist) -> None:
        adapter = SimpleNamespace(
            complete=lambda system, user, response_schema=None: SimpleNamespace(
                parsed=None, text="I think this is a power supply."
            )
        )
        explanation = generate_explanation(quickstart_netlist, adapter=adapter)
        assert explanation.source == "heuristic"
        assert any("no usable JSON" in warning for warning in explanation.warnings)


# ---------------------------------------------------------------------------
# Serialisation
# ---------------------------------------------------------------------------


class TestExplanationOutput:
    def test_it_serialises_with_all_required_keys(self, quickstart_netlist: PhysicalNetlist) -> None:
        explanation = generate_explanation(quickstart_netlist)
        payload = explanation.to_dict()
        assert set(payload) == {"summary", "modules", "net_names", "validation", "source", "warnings"}
        for module in payload["modules"]:
            assert {"name", "role", "designators", "evidence_pins", "evidence_nets"} <= set(module)
        for entry in payload["net_names"]:
            assert {"net", "name", "rationale", "evidence_pins", "evidence_nets"} <= set(entry)

    def test_it_writes_utf8_json(self, tmp_path: Path) -> None:
        explanation = Explanation(summary="中文摘要", source="heuristic")
        path = write_explanation(explanation, tmp_path / "explain.json")
        text = path.read_text(encoding="utf-8")
        assert "中文摘要" in text
        assert json.loads(text)["summary"] == "中文摘要"