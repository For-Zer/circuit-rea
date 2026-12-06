"""Tests for the schematic builder.

Three layers, each failing for a different reason:

* **pure planning** — zone assignment, placement pitch and trunk wiring are computed without the
  editor, so they can be asserted cheaply and they pin the geometry rules the editor depends on;
* **round trip** — the acceptance criterion: build a real ``.eprj3``, close it, reopen from disk,
  export its netlist, and require F1 == 1.0 against the input (integration, needs the desktop app);
* **cleanup guard** — the teardown helper must delete only throwaway projects.
"""

from __future__ import annotations

from pathlib import Path

import pytest
from conftest import (
    PROJECT_ROOT,
    PROTECTED_PROJECT_NAMES,
    SCRATCH_PROJECT_PREFIXES,
    remove_scratch_project,
)

from circuit_rea.ingest import discover_package
from circuit_rea.reconstruct import PhysicalNetlist, reconstruct_from_package
from circuit_rea.sch_builder import (
    GRID_MM,
    ROW_MM,
    STUB_LENGTH_MM,
    SchematicBuildError,
    WireSegment,
    build_schematic,
    classify_zone,
    plan_placement,
    plan_trunk_wiring,
)

QUICKSTART = Path("tests/data/quickstart_export")


@pytest.fixture(scope="module")
def quickstart_netlist() -> PhysicalNetlist:
    """The reconstructed netlist of the official quickstart board (real data, 33 parts)."""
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


# ---------------------------------------------------------------------------
# Zone classification
# ---------------------------------------------------------------------------


class TestZoneClassification:
    def test_power_input_goes_to_the_power_zone(self, quickstart_netlist: PhysicalNetlist) -> None:
        dc1 = next(c for c in quickstart_netlist.components if c.designator == "DC1")
        assert classify_zone(dc1).key == "power"

    def test_connectors_go_to_the_interface_zone(self, quickstart_netlist: PhysicalNetlist) -> None:
        for designator in ("P1", "P4", "P6"):
            component = next(
                c for c in quickstart_netlist.components if c.designator == designator
            )
            assert classify_zone(component).key == "interface"

    def test_leds_go_to_the_indicator_zone(self, quickstart_netlist: PhysicalNetlist) -> None:
        led = next(c for c in quickstart_netlist.components if c.designator == "LED1")
        assert classify_zone(led).key == "passive"

    def test_a_designator_with_an_led_prefix_is_not_power(self) -> None:
        """``LED1`` starts with ``L``, which the power-prefix list would otherwise swallow.

        A light-emitting diode is an indicator, not a power entry part; classifying it as power would
        put it in the wrong functional block and, worse, imply a supply rail that does not exist.
        """
        from circuit_rea.reconstruct import PhysicalComponent, PhysicalPad, PlacementEntry

        led = PhysicalComponent(
            designator="LED1",
            placement=PlacementEntry(
                designator="LED1",
                mid_x=10.0,
                mid_y=-10.0,
                rotation_deg=0.0,
                side="T",
                footprint="LED-TH_BD3.0",
                device="LED",
                comment="LED",
                value="LED",
                pins=2,
            ),
            pads=[PhysicalPad(x=10.0, y=-10.0, side="T", designator="LED1", pin="1", net="A")],
            pin_count=2,
            origin="geometry",
        )
        assert classify_zone(led).key == "passive"

    def test_classification_is_deterministic(self, quickstart_netlist: PhysicalNetlist) -> None:
        first = {c.designator: classify_zone(c).key for c in quickstart_netlist.components}
        second = {c.designator: classify_zone(c).key for c in quickstart_netlist.components}
        assert first == second

    def test_every_component_lands_in_exactly_one_zone(
        self, quickstart_netlist: PhysicalNetlist
    ) -> None:
        zones = {classify_zone(c).key for c in quickstart_netlist.components}
        assert zones <= {"power", "control", "interface", "passive"}


# ---------------------------------------------------------------------------
# Placement
# ---------------------------------------------------------------------------


class TestPlacement:
    def test_every_component_gets_one_planned_symbol(
        self, quickstart_netlist: PhysicalNetlist
    ) -> None:
        plan = plan_placement(quickstart_netlist)
        assert {item.designator for item in plan} == {
            component.designator for component in quickstart_netlist.components
        }

    def test_symbols_never_share_a_slot(self, quickstart_netlist: PhysicalNetlist) -> None:
        """Two symbols at the same anchor would place on top of each other."""
        plan = plan_placement(quickstart_netlist)
        anchors = {(round(item.x, 3), round(item.y, 3)) for item in plan}
        assert len(anchors) == len(plan)

    def test_pitch_clears_the_widest_symbol(self) -> None:
        """Measured: the widest placed body is 35 mm and each side can add a stub length.

        A smaller pitch let neighbouring bodies overlap, which the editor resolved by merging pins
        of different nets — measured as F1 dropping from 1.0 to 0.71 at a 25.4 mm pitch.
        """
        assert GRID_MM >= 35.0 + 2 * STUB_LENGTH_MM
        assert ROW_MM >= 26.5 + STUB_LENGTH_MM

    def test_planning_is_reproducible(self, quickstart_netlist: PhysicalNetlist) -> None:
        first = [item.to_dict() for item in plan_placement(quickstart_netlist)]
        second = [item.to_dict() for item in plan_placement(quickstart_netlist)]
        assert first == second

    def test_pin_count_is_carried_from_the_netlist(
        self, quickstart_netlist: PhysicalNetlist
    ) -> None:
        plan = {item.designator: item for item in plan_placement(quickstart_netlist)}
        dc1 = next(c for c in quickstart_netlist.components if c.designator == "DC1")
        assert plan["DC1"].pin_count == len(dc1.pads)


# ---------------------------------------------------------------------------
# Trunk wiring
# ---------------------------------------------------------------------------


class TestTrunkWiring:
    @staticmethod
    def _pins_from(netlist: PhysicalNetlist) -> dict[str, list[dict[str, object]]]:
        """Synthetic pin geometry laid out like the real page, without touching the editor."""
        plan = plan_placement(netlist)
        pins: dict[str, list[dict[str, object]]] = {}
        for item in plan:
            component = next(
                c for c in netlist.components if c.designator == item.designator
            )
            left = item.x - GRID_MM * 0.35
            pins[item.designator] = [
                {
                    "number": pad.pin,
                    "x": left + index * 10.0,
                    "y": item.y,
                    "side": "left" if index % 2 == 0 else "right",
                }
                for index, pad in enumerate(component.pads)
                if pad.pin is not None
            ]
        return pins

    def test_every_segment_is_axis_aligned(self, quickstart_netlist: PhysicalNetlist) -> None:
        pins = self._pins_from(quickstart_netlist)
        segments, _warnings = plan_trunk_wiring(quickstart_netlist, pins)
        assert segments
        for segment in segments:
            horizontal = abs(segment.y0 - segment.y1) < 1e-9
            vertical = abs(segment.x0 - segment.x1) < 1e-9
            assert horizontal or vertical, segment

    def test_segments_have_non_zero_length(self, quickstart_netlist: PhysicalNetlist) -> None:
        pins = self._pins_from(quickstart_netlist)
        segments, _warnings = plan_trunk_wiring(quickstart_netlist, pins)
        for segment in segments:
            assert abs(segment.x1 - segment.x0) > 1e-9 or abs(segment.y1 - segment.y0) > 1e-9

    def test_each_net_gets_a_contiguous_trunk(self, quickstart_netlist: PhysicalNetlist) -> None:
        """Trunks are emitted as pieces between drop points, so every drop is a real endpoint."""
        pins = self._pins_from(quickstart_netlist)
        segments, _warnings = plan_trunk_wiring(quickstart_netlist, pins)
        for net in {segment.net for segment in segments}:
            drops = {
                (round(segment.x0, 3), round(segment.y1, 3))
                for segment in segments
                if segment.net == net and abs(segment.x0 - segment.x1) < 1e-9
            }
            trunks = [
                segment
                for segment in segments
                if segment.net == net and abs(segment.y0 - segment.y1) < 1e-9
            ]
            if len(drops) <= 1:
                continue
            assert trunks, net
            trunk_endpoints = {
                (round(segment.x0, 3), round(segment.y0, 3)) for segment in trunks
            } | {(round(segment.x1, 3), round(segment.y0, 3)) for segment in trunks}
            for drop in drops:
                assert drop in trunk_endpoints, (net, drop)

    def test_wire_segment_serialises_for_the_editor(self) -> None:
        segment = WireSegment(1.0, 2.0, 3.0, 2.0, "NET_A")
        assert segment.to_dict() == {"line": [1.0, 2.0, 3.0, 2.0], "net": "NET_A"}

    def test_an_empty_netlist_is_rejected(self) -> None:
        empty = PhysicalNetlist(components=[], pads=[])

        with pytest.raises(SchematicBuildError, match="no components"):
            build_schematic(empty)


# ---------------------------------------------------------------------------
# Teardown guard
# ---------------------------------------------------------------------------


class TestCleanupGuard:
    @staticmethod
    def _make(root: Path, name: str) -> Path:
        path = root / name
        (path / "pcb").mkdir(parents=True)
        (path / f"{name}.eprj3").write_text("{}", encoding="utf-8")
        return path

    def test_removes_a_throwaway_project(self, tmp_path: Path) -> None:
        scratch = self._make(tmp_path, "crea-test-12345")
        remove_scratch_project(scratch, project_root=tmp_path)
        assert not scratch.exists()

    def test_removes_a_build_result(self, tmp_path: Path) -> None:
        from types import SimpleNamespace

        scratch = self._make(tmp_path, "crea-test-999")
        remove_scratch_project(SimpleNamespace(project_path=scratch), project_root=tmp_path)
        assert not scratch.exists()

    def test_never_removes_a_project_outside_the_root(self, tmp_path: Path) -> None:
        nested = self._make(tmp_path / "nested", "crea-test-1")
        remove_scratch_project(nested, project_root=tmp_path)
        assert nested.exists(), "a nested folder is not a direct child of the root"

    def test_never_removes_a_protected_demo_project(self, tmp_path: Path) -> None:
        for name in PROTECTED_PROJECT_NAMES:
            demo = self._make(tmp_path, name)
            remove_scratch_project(demo, project_root=tmp_path)
            assert demo.exists()

    def test_never_removes_a_name_without_the_scratch_prefix(self, tmp_path: Path) -> None:
        user_project = self._make(tmp_path, "呼吸灯板-555")
        remove_scratch_project(user_project, project_root=tmp_path)
        assert user_project.exists()

    def test_a_missing_project_is_a_no_op(self, tmp_path: Path) -> None:
        remove_scratch_project(tmp_path / "crea-test-gone", project_root=tmp_path)

    def test_prefixes_are_all_scratch_markers(self) -> None:
        assert SCRATCH_PROJECT_PREFIXES == ("crea-test-",)


# ---------------------------------------------------------------------------
# Real round trip (the acceptance criterion)
# ---------------------------------------------------------------------------


@pytest.mark.integration
class TestSchematicRoundTrip:
    """Build a real project, reopen it from disk, and require netlist F1 == 1.0."""

    @pytest.fixture(scope="class")
    @staticmethod
    def rebuilt(quickstart_netlist: PhysicalNetlist, tmp_path_factory) -> dict:
        from circuit_rea.sch_builder import build_and_verify_schematic

        result = build_and_verify_schematic(
            quickstart_netlist,
            friendly_name="crea-test-sch-roundtrip",
            project_root=PROJECT_ROOT,
        )
        try:
            yield {"result": result, "netlist": quickstart_netlist}
        finally:
            remove_scratch_project(result, project_root=PROJECT_ROOT)

    def test_the_rebuilt_netlist_is_topologically_identical(self, rebuilt: dict) -> None:
        result = rebuilt["result"]
        assert result.f1 == pytest.approx(1.0), (result.f1, result.f1_detail)
        detail = result.f1_detail or {}
        assert detail["precision"] == pytest.approx(1.0)
        assert detail["recall"] == pytest.approx(1.0)
        assert detail["missing_connections"] == []
        assert detail["extra_connections"] == []

    def test_every_component_was_placed(self, rebuilt: dict) -> None:
        result = rebuilt["result"]
        assert len(result.placed) == len(rebuilt["netlist"].components)

    def test_the_project_is_a_real_editable_eprj3(self, rebuilt: dict) -> None:
        result = rebuilt["result"]
        assert result.eprj3_path.exists()
        assert result.eprj3_path.suffix == ".eprj3"
        project = result.project_path
        assert list(project.glob("*.eprj3"))
        assert list(project.glob("pcb/*.epcb2")) or list(project.glob("**/*.epcb2"))

    def test_both_barriers_confirmed(self, rebuilt: dict) -> None:
        result = rebuilt["result"]
        assert result.consistent is True
        assert result.persist_ms >= 0.0

    def test_wires_were_drawn_for_every_net(self, rebuilt: dict) -> None:
        result = rebuilt["result"]
        assert result.wire_segments > 0
        assert result.net_labels == len(
            {pad.net for component in rebuilt["netlist"].components for pad in component.pads if pad.net}
        )

    def test_the_build_report_is_written(self, rebuilt: dict, tmp_path: Path) -> None:
        from circuit_rea.sch_builder import write_build_report

        path = write_build_report(rebuilt["result"], tmp_path / "schematic_rebuild.json")
        assert path.exists()
        assert "f1" in path.read_text(encoding="utf-8")