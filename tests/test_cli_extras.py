"""Tests for the ``circuit_rea analyze`` CLI surface.

The CLI is where the opt-in extras are switched on, so these tests check the wiring rather than the
feature internals: that the flags exist, that they are honoured, and that a failing extra does not
destroy the base analysis report.
"""

from __future__ import annotations

import json
from pathlib import Path
from types import SimpleNamespace

import pytest

from circuit_rea.cli import main


def test_help_lists_the_extras(capsys) -> None:
    with pytest.raises(SystemExit):
        main(["analyze", "--help"])
    text = capsys.readouterr().out
    for expected in ("--rebuild-sch", "--explain", "--project-root", "--prod-dir", "--out"):
        assert expected in text


def test_analyze_is_the_only_required_subcommand(capsys) -> None:
    with pytest.raises(SystemExit):
        main([])


def test_an_unknown_subcommand_is_rejected() -> None:
    with pytest.raises(SystemExit):
        main(["explain"])


class TestExtrasWiring:
    """The extras are recorded in the report and never take the base analysis down with them."""

    @staticmethod
    def _fake_result(tmp_path: Path) -> SimpleNamespace:
        """A minimal ReconstructionResult-shaped object, so no editor or Gerber work happens."""
        from circuit_rea.reconstruct import (
            PhysicalComponent,
            PhysicalNetlist,
            PhysicalPad,
        )
        from circuit_rea.ingest import PlacementEntry

        netlist = PhysicalNetlist(
            components=[
                PhysicalComponent(
                    designator="R1",
                    placement=PlacementEntry(
                        designator="R1",
                        mid_x=0.0,
                        mid_y=0.0,
                        rotation_deg=0.0,
                        side="T",
                        footprint="R0402",
                        device="1k",
                        comment="1k",
                        value="1k",
                        pins=2,
                    ),
                    pads=[
                        PhysicalPad(x=0.0, y=0.0, side="T", designator="R1", pin="1", net="A"),
                        PhysicalPad(x=1.0, y=0.0, side="T", designator="R1", pin="2", net="B"),
                    ],
                    pin_count=2,
                    origin="geometry",
                )
            ],
            pads=[],
        )
        return SimpleNamespace(
            netlist=netlist,
            alignment=SimpleNamespace(match_rate=1.0, to_dict=lambda: {}, matched=1, total=1),
            geometry=None,
            probe_netlist=None,
            cross_check=None,
            warnings=[],
            package=_NullPackage(),
        )

    def test_a_failing_extra_is_recorded_not_raised(self, tmp_path: Path, monkeypatch) -> None:
        from circuit_rea import cli as cli_module
        from circuit_rea import sch_builder

        fake = self._fake_result(tmp_path)
        monkeypatch.setattr(cli_module, "discover_package", lambda *_a, **_k: _NullPackage())
        monkeypatch.setattr(
            cli_module, "reconstruct_from_package", lambda *_a, **_k: fake
        )

        def explode(*_args, **_kwargs):
            raise RuntimeError("editor not available")

        monkeypatch.setattr(sch_builder, "build_and_verify_schematic", explode)

        report, _viewer = cli_module.analyze(
            tmp_path, tmp_path / "out", build_geometry=False, rebuild_sch=True
        )
        schematic = report["extras"]["schematic"]
        assert "editor not available" in schematic["error"]
        assert schematic["f1"] is None
        # The base report still exists and is still valid.
        assert (tmp_path / "out" / "report.json").exists()

    def test_explain_writes_explain_json(self, tmp_path: Path, monkeypatch) -> None:
        from circuit_rea import cli as cli_module

        fake = self._fake_result(tmp_path)
        monkeypatch.setattr(cli_module, "discover_package", lambda *_a, **_k: _NullPackage())
        monkeypatch.setattr(
            cli_module, "reconstruct_from_package", lambda *_a, **_k: fake
        )

        report, _viewer = cli_module.analyze(
            tmp_path, tmp_path / "out", build_geometry=False, explain=True
        )
        assert "explain" in report["extras"]
        explain_path = Path(report["extras"]["explain"]["path"])
        assert explain_path.exists()
        payload = json.loads(explain_path.read_text(encoding="utf-8"))
        assert set(payload) >= {"summary", "modules", "net_names", "validation", "source"}

    def test_without_the_flags_no_extras_are_run(self, tmp_path: Path, monkeypatch) -> None:
        from circuit_rea import cli as cli_module

        fake = self._fake_result(tmp_path)
        monkeypatch.setattr(cli_module, "discover_package", lambda *_a, **_k: _NullPackage())
        monkeypatch.setattr(
            cli_module, "reconstruct_from_package", lambda *_a, **_k: fake
        )
        report, _viewer = cli_module.analyze(tmp_path, tmp_path / "out", build_geometry=False)
        assert "extras" not in report

    def test_the_schematic_f1_gates_acceptance(self, tmp_path: Path, monkeypatch) -> None:
        from circuit_rea import cli as cli_module
        from circuit_rea import sch_builder

        fake = self._fake_result(tmp_path)
        monkeypatch.setattr(cli_module, "discover_package", lambda *_a, **_k: _NullPackage())
        monkeypatch.setattr(
            cli_module, "reconstruct_from_package", lambda *_a, **_k: fake
        )

        built = sch_builder.SchematicBuildResult(
            project_path=tmp_path,
            eprj3_path=tmp_path / "x.eprj3",
            schematic_name="S",
            page_name="P",
            f1=1.0,
        )
        monkeypatch.setattr(
            sch_builder, "build_and_verify_schematic", lambda *_a, **_k: built
        )
        report, _viewer = cli_module.analyze(
            tmp_path, tmp_path / "out", build_geometry=False, rebuild_sch=True
        )
        assert report["acceptance"]["sch_f1"] == 1.0
        assert report["acceptance"]["sch_f1_ok"] is True


class _NullPackage:
    """A package stub: ``analyze`` only iterates ``files`` and counts ``bom``/``placements``."""

    files: list = []
    bom: list = []
    placements: list = []
    warnings: list = []
    root = "stub"

    def close(self) -> None:
        return None

    def pick_geometry_package(self):
        """Return ``(top, bottom, outline_path)`` like the real package does."""
        return (None, None, None)