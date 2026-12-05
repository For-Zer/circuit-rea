"""Tests for physical netlist reconstruction, F1 scoring, and the HTML viewer.

The real-data tests use the 555 production package.  That package is deliberately awkward and
each awkwardness is pinned here as a regression:

* the geometry lives in three sibling zips with identical file names but different content, one
  being a ~10 mm test board;
* each zip carries its *own* flying-probe file whose coordinates match only its own Gerber;
* ``.GTL`` tracks in two of the zips live in a different coordinate frame from the pads, so a
  purely geometric netlist cannot be trusted there — which is exactly why the reconstruction
  prefers the test-point netlist and only *cross-checks* against geometry.
"""

from __future__ import annotations

import json
from pathlib import Path

import pytest
from shapely.geometry import box

from eda_core.netlist import PinRef, parse_jlceda_netlist

from circuit_rea.ingest import PlacementEntry, discover_package
from circuit_rea.reconstruct import (
    PhysicalComponent,
    PhysicalNetlist,
    PhysicalPad,
    align_probe_to_gerber,
    build_netlist_from_test_points,
    infer_pin_numbers,
    keep_pad_connected_copper,
    load_test_point_data,
    parse_test_point_netlist,
    reconstruct_from_package,
    score_against_schematic,
)
from circuit_rea.viewer import build_viewer_data, render_viewer_html, write_viewer

REAL_EXPORT = Path("C:/Users/Admin/Documents/LCEDA-Pro/projects/呼吸灯板-555/export")
TRUTH_JSON = Path("E:/geminiworker/eda-core/tests/data/netlist_555_page0.json")

needs_real_package = pytest.mark.skipif(
    not REAL_EXPORT.exists(), reason="real 555 export package not present"
)
needs_truth = pytest.mark.skipif(
    not TRUTH_JSON.exists(), reason="captured 555 netlist fixture not present"
)


# ---------------------------------------------------------------------------
# Synthetic fixtures
# ---------------------------------------------------------------------------

PROBE_JSON = {
    "lengthUnit": "mil",
    "components": {
        "fields": ["COMPONENT_NO", "COMPONENT_NAME", "LAYER", "X_COORDINATE", "Y_COORDINATE", "ANGLE"],
        "rows": [
            [1, "R1", "T", 393.7008, 393.7008, 0],
            [2, "R2", "T", 787.4016, 393.7008, 0],
        ],
    },
    "pins": {
        "fields": [
            "PIN_NO", "PIN_NAME", "PIN_X", "PIN_Y", "LAYER", "PIN_TYPE", "NET_NAME",
            "NET_TYPE", "PAD_SHAPE", "PAD_SIZEX", "PAD_SIZEY", "HOLE_SIZE", "HOLE_LEN", "PAD_ANGLE",
        ],
        "rows": [
            [1, "R1_1", 393.7008, 377.9528, "T", "SMD", "VIN", "", "R", 19.685, 21.26, 0, 0, 0],
            [2, "R1_2", 393.7008, 409.4488, "T", "SMD", "MID", "", "R", 19.685, 21.26, 0, 0, 0],
            # A through-hole pad appears once per copper layer.
            [3, "R2_1", 787.4016, 377.9528, "T", "TH", "MID", "", "C", 19.685, 19.685, 15.0, 0, 0],
            [3, "R2_1", 787.4016, 377.9528, "B", "TH", "MID", "", "C", 19.685, 19.685, 15.0, 0, 0],
            [4, "R2_2", 787.4016, 409.4488, "T", "SMD", "GND", "GND", "R", 19.685, 21.26, 0, 0, 0],
        ],
    },
}


def placements() -> list[PlacementEntry]:
    return [
        PlacementEntry(designator="R1", mid_x=10.0, mid_y=10.0, pins=2, footprint="R0402"),
        PlacementEntry(designator="R2", mid_x=20.0, mid_y=10.0, pins=2, footprint="R0402"),
    ]


# ---------------------------------------------------------------------------
# Test-point parsing
# ---------------------------------------------------------------------------


class TestParseTestPoints:
    def test_parses_components_and_pins_with_unit_conversion(self) -> None:
        parsed = parse_test_point_netlist(json.dumps(PROBE_JSON))
        assert parsed is not None
        assert parsed["unit"] == "mil"
        assert parsed["scale"] == pytest.approx(0.0254)
        # 393.7008 mil = 10.0 mm
        assert len(parsed["pins"]) == 5
        first = parsed["pins"][0]
        assert first["designator"] == "R1"
        assert first["pin"] == "1"
        assert first["net"] == "VIN"
        assert first["x"] == pytest.approx(10.0, abs=1e-4)
        assert first["y"] == pytest.approx(9.6, abs=1e-4)
        assert len(parsed["components"]) == 2

    def test_rejects_non_probe_payloads(self) -> None:
        assert parse_test_point_netlist("not json") is None
        assert parse_test_point_netlist("{}") is None
        assert parse_test_point_netlist('{"pins": {"fields": ["X"]}}') is None
        assert parse_test_point_netlist("[]") is None


class TestBuildFromTestPoints:
    def test_collapses_through_hole_rows(self) -> None:
        probe = parse_test_point_netlist(json.dumps(PROBE_JSON))
        netlist = build_netlist_from_test_points(probe, placements())
        # R2.1 appears twice (top and bottom); the netlist must hold it once.
        assert len(netlist.pads) == 4
        refs = {(pad.designator, pad.pin) for pad in netlist.pads}
        assert refs == {("R1", "1"), ("R1", "2"), ("R2", "1"), ("R2", "2")}

    def test_groups_nets_and_components(self) -> None:
        probe = parse_test_point_netlist(json.dumps(PROBE_JSON))
        netlist = build_netlist_from_test_points(probe, placements())
        assert netlist.net_pin_counts() == {"VIN": 1, "MID": 2, "GND": 1}
        components = {component.designator: component for component in netlist.components}
        assert components["R1"].pin_count == 2
        assert components["R1"].origin == "test-point"
        assert components["R1"].placement is not None

    def test_builds_a_valid_netlist_graph(self) -> None:
        probe = parse_test_point_netlist(json.dumps(PROBE_JSON))
        netlist = build_netlist_from_test_points(probe, placements())
        graph = netlist.to_netlist_graph()
        graph.validate()
        assert graph.pin_to_net[PinRef("R1", "1")] == "VIN"
        assert graph.pin_to_net[PinRef("R2", "1")] == "MID"

    def test_reports_placements_without_probe_pads(self) -> None:
        probe = parse_test_point_netlist(json.dumps(PROBE_JSON))
        extra = [*placements(), PlacementEntry(designator="R9", mid_x=1.0, mid_y=1.0, pins=2)]
        netlist = build_netlist_from_test_points(probe, extra)
        assert any("R9" in warning for warning in netlist.warnings)

    def test_conflicting_nets_are_reported(self) -> None:
        payload = json.loads(json.dumps(PROBE_JSON))
        payload["pins"]["rows"].append(
            [5, "R1_1", 393.7008, 377.9528, "B", "TH", "OTHER", "", "C", 19.7, 19.7, 15, 0, 0]
        )
        probe = parse_test_point_netlist(json.dumps(payload))
        netlist = build_netlist_from_test_points(probe, placements())
        assert any("conflicting nets" in warning for warning in netlist.warnings)

    def test_applies_the_alignment(self) -> None:
        from circuit_rea.cpl_align import AlignTransform, AlignmentResult

        probe = parse_test_point_netlist(json.dumps(PROBE_JSON))
        alignment = AlignmentResult(transform=AlignTransform(dx=100.0, dy=-50.0))
        netlist = build_netlist_from_test_points(probe, placements(), alignment=alignment)
        first = next(pad for pad in netlist.pads if (pad.designator, pad.pin) == ("R1", "1"))
        assert first.x == pytest.approx(110.0)
        assert first.y == pytest.approx(9.6 - 50.0)


# ---------------------------------------------------------------------------
# Pin inference and pad attribution
# ---------------------------------------------------------------------------


class TestPinInference:
    def test_two_pad_parts_number_by_y(self) -> None:
        pads = [
            PhysicalPad(x=0.0, y=0.42, designator="R1", net="A"),
            PhysicalPad(x=0.0, y=-0.42, designator="R1", net="B"),
        ]
        numbered = infer_pin_numbers(pads)
        assert [(pad.pin, pad.net) for pad in numbered] == [("1", "A"), ("2", "B")]

    def test_multi_pad_parts_number_counter_clockwise(self) -> None:
        # Four pads at the compass points; ordering must start at +X and go CCW.
        pads = [
            PhysicalPad(x=1.0, y=0.0, designator="U1"),
            PhysicalPad(x=0.0, y=1.0, designator="U1"),
            PhysicalPad(x=-1.0, y=0.0, designator="U1"),
            PhysicalPad(x=0.0, y=-1.0, designator="U1"),
        ]
        numbered = infer_pin_numbers(pads)
        assert [(round(pad.x, 3), round(pad.y, 3), pad.pin) for pad in numbered] == [
            (1.0, 0.0, "1"),
            (0.0, 1.0, "2"),
            (-1.0, 0.0, "3"),
            (0.0, -1.0, "4"),
        ]

    def test_empty_input(self) -> None:
        assert infer_pin_numbers([]) == []


# ---------------------------------------------------------------------------
# Purely geometric netlist
# ---------------------------------------------------------------------------


GERBER_TOP_TEMPLATE = """\
G04 Layer: TopLayer*
%FSLAX45Y45*%
%MOMM*%
%ADD10C,0.600*%
%ADD11C,0.250*%
G54D10*
G01X{pad1}Y{pad1y}D03*
G01X{pad2}Y{pad2y}D03*
G54D11*
G01X{t1}Y{t1y}D02*
G01X{t2}Y{t2y}D01*
M02*
"""


class TestKeepPadConnected:
    def test_drops_floating_traces(self) -> None:
        from eda_core.geometry.gerber_parser import parse_gerber

        # Two pads joined by a trace, plus one trace far away touching nothing.
        source = (
            "%FSLAX45Y45*%\n%MOMM*%\n%ADD10C,0.6*%\n%ADD11C,0.25*%\n"
            "G54D10*\nG01X100000Y100000D03*\nG01X300000Y100000D03*\n"
            "G54D11*\nG01X100000Y100000D02*\nG01X300000Y100000D01*\n"
            "G01X5000000Y5000000D02*\nG01X9000000Y9000000D01*\n"
            "M02*\n"
        )
        layer = parse_gerber(source)
        assert len(layer.strokes) == 2
        kept = keep_pad_connected_copper(layer)
        assert len(kept.strokes) == 1
        assert any("floating" in warning for warning in kept.warnings)

    def test_keeps_a_chain_attached_to_a_pad(self) -> None:
        from eda_core.geometry.gerber_parser import parse_gerber

        # A pad, a segment touching it, and a second segment touching the first.
        source = (
            "%FSLAX45Y45*%\n%MOMM*%\n%ADD10C,0.6*%\n%ADD11C,0.25*%\n"
            "G54D10*\nG01X100000Y100000D03*\n"
            "G54D11*\nG01X100000Y100000D02*\nG01X300000Y100000D01*\n"
            "G01X300000Y100000D02*\nG01X500000Y100000D01*\n"
            "M02*\n"
        )
        kept = keep_pad_connected_copper(parse_gerber(source))
        assert len(kept.strokes) == 2


@needs_real_package
class TestRealReconstruction:
    @pytest.fixture(scope="class")
    @staticmethod
    def result() -> "object":
        """One reconstruction shared by every assertion in this class."""
        package = discover_package(REAL_EXPORT)
        return reconstruct_from_package(package)

    def test_alignment_is_identity_with_full_pad_match(self, result) -> None:
        assert result.alignment.total == 26
        assert result.alignment.match_rate == 1.0
        assert result.alignment.transform.dx == pytest.approx(0.0, abs=0.05)
        assert result.alignment.transform.dy == pytest.approx(0.0, abs=0.05)

    def test_netlist_comes_from_test_points(self, result) -> None:
        assert result.netlist.origin == "test-point"
        assert len(result.netlist.components) == 26
        assert len(result.netlist.pads) == 87
        assert len(result.netlist.net_pin_counts()) == 37

    def test_probe_file_is_read_from_the_selected_archive(self, result) -> None:
        """The probe must describe the same board as the chosen Gerber, at zero offset."""
        assert any("offset (0.0000, 0.0000)" in warning for warning in result.warnings)
        # C1's pads sit at the board coordinates the Gerber uses.
        c1 = next(c for c in result.netlist.components if c.designator == "C1")
        assert {round(pad.x, 2) for pad in c1.pads} == {66.0}
        assert c1.pads[0].net in {"THR", "THR_C"}

    def test_named_nets_match_the_schematic(self, result) -> None:
        counts = result.netlist.net_pin_counts()
        assert counts["GND"] == 9
        assert counts["VBUS"] == 8
        assert counts["SYS"] == 7
        assert counts["THR"] == 5

    def test_geometry_netlist_is_also_built(self, result) -> None:
        assert result.geometry is not None
        assert result.geometry.origin == "geometry"
        assert len(result.geometry.components) == 26
        # The geometric path sees fewer pads than the probe because some pads sit on the
        # bottom layer and some are not attributed to a footprint.
        assert 0 < len(result.geometry.pads) <= 87

    def test_cross_check_is_reported(self, result) -> None:
        assert result.cross_check is not None
        assert 0.0 <= result.cross_check.f1 <= 1.0
        assert any("cross-checked" in warning for warning in result.warnings)

    @needs_truth
    def test_authoritative_netlist_matches_the_schematic_exactly(self, result) -> None:
        truth = parse_jlceda_netlist(TRUTH_JSON.read_text(encoding="utf-8"))
        report = score_against_schematic(result.netlist, truth)
        assert report.f1 == 1.0
        assert report.precision == 1.0
        assert report.recall == 1.0
        assert report.missing_connections == []
        assert report.extra_connections == []

    def test_result_serializes(self, result) -> None:
        payload = json.loads(json.dumps(result.to_dict(), ensure_ascii=False))
        assert payload["alignment"]["match_rate"] == 1.0
        assert payload["netlist"]["origin"] == "test-point"
        assert payload["geometry_netlist"]["origin"] == "geometry"
        assert payload["cross_check"]["f1"] >= 0.0


@needs_real_package
class TestProbeToGerberAlignment:
    """The probe and its own Gerber share a frame; a foreign Gerber must not align."""

    def test_own_zip_aligns_at_zero_offset(self) -> None:
        from eda_core.geometry.gerber_parser import parse_gerber_file

        package = discover_package(REAL_EXPORT)
        top_path, bottom_path, _outline = package.pick_geometry_package()
        probe = load_test_point_data(package)
        assert probe is not None
        alignment = align_probe_to_gerber(
            probe, parse_gerber_file(top_path), parse_gerber_file(bottom_path)
        )
        assert alignment.transform.dx == pytest.approx(0.0, abs=0.05)
        assert alignment.transform.dy == pytest.approx(0.0, abs=0.05)
        assert alignment.match_rate >= 0.99

    def test_foreign_zip_does_not_align_cleanly(self) -> None:
        from eda_core.geometry.gerber_parser import parse_gerber_file

        package = discover_package(REAL_EXPORT)
        probe = load_test_point_data(package)
        assert probe is not None
        sets = package.all_geometry_packages()
        micro = next(
            item
            for item in sets
            if item[2] is not None and "breathing-led" in str(item[2])
        )
        assert micro[0] is not None
        alignment = align_probe_to_gerber(probe, parse_gerber_file(micro[0]), None)
        # A ~10 mm test board cannot host this board's 100x64 mm pad cloud.
        assert alignment.match_rate < 0.95


# ---------------------------------------------------------------------------
# F1 scoring against a truth netlist
# ---------------------------------------------------------------------------


class TestScoreAgainstSchematic:
    def _physical(self) -> PhysicalNetlist:
        pads = [
            PhysicalPad(x=0, y=0, designator="R1", pin="1", net="VIN"),
            PhysicalPad(x=1, y=0, designator="R1", pin="2", net="MID"),
            PhysicalPad(x=2, y=0, designator="R2", pin="1", net="MID"),
            PhysicalPad(x=3, y=0, designator="R2", pin="2", net="GND"),
            PhysicalPad(x=4, y=0, designator="R3", pin="1", net="GND"),
        ]
        components = [
            PhysicalComponent(designator="R1", pads=pads[0:2], pin_count=2),
            PhysicalComponent(designator="R2", pads=pads[2:4], pin_count=2),
            PhysicalComponent(designator="R3", pads=pads[4:5], pin_count=1),
        ]
        return PhysicalNetlist(components=components, pads=pads)

    def test_identical_connectivity_scores_one(self) -> None:
        physical = self._physical()
        graph = physical.to_netlist_graph()
        report = score_against_schematic(physical, graph)
        assert report.f1 == 1.0
        assert report.missing_connections == []

    def test_accepts_raw_netlist_json(self) -> None:
        physical = self._physical()
        payload = json.dumps(
            {
                "components": {
                    "a": {"props": {"Designator": "R1"}, "pinInfoMap": {"1": {"net": "VIN"}, "2": {"net": "MID"}}},
                    "b": {"props": {"Designator": "R2"}, "pinInfoMap": {"1": {"net": "MID"}, "2": {"net": "GND"}}},
                    "c": {"props": {"Designator": "R3"}, "pinInfoMap": {"1": {"net": "GND"}}},
                }
            }
        )
        report = score_against_schematic(physical, payload)
        assert report.f1 == 1.0

    def test_broken_net_is_detected(self) -> None:
        """A pad moved onto its own private net must cost recall, not just precision."""
        truth = self._physical()
        broken_pads = [
            PhysicalPad(x=0, y=0, designator="R1", pin="1", net="VIN"),
            PhysicalPad(x=1, y=0, designator="R1", pin="2", net="MID"),
            # R2.1 no longer shares MID: this is the broken connection.
            PhysicalPad(x=2, y=0, designator="R2", pin="1", net="DANGLING"),
            PhysicalPad(x=3, y=0, designator="R2", pin="2", net="GND"),
            PhysicalPad(x=4, y=0, designator="R3", pin="1", net="GND"),
        ]
        broken = PhysicalNetlist(
            components=[
                PhysicalComponent(designator="R1", pads=broken_pads[0:2], pin_count=2),
                PhysicalComponent(designator="R2", pads=broken_pads[2:4], pin_count=2),
                PhysicalComponent(designator="R3", pads=broken_pads[4:5], pin_count=1),
            ],
            pads=broken_pads,
        )
        report = score_against_schematic(broken, truth.to_netlist_graph())
        assert report.f1 < 1.0
        assert report.recall < 1.0
        assert report.missing_connections


# ---------------------------------------------------------------------------
# Viewer
# ---------------------------------------------------------------------------


class TestViewer:
    def _netlist(self) -> PhysicalNetlist:
        pads = [
            PhysicalPad(x=10.0, y=20.0, designator="R1", pin="1", net="VIN", area_mm2=0.5),
            PhysicalPad(x=10.0, y=21.0, designator="R1", pin="2", net="GND", area_mm2=0.5),
            PhysicalPad(x=20.0, y=20.0, designator="R2", pin="1", net="VIN", area_mm2=0.5),
            PhysicalPad(x=20.0, y=21.0, designator="R2", pin="2", net="GND", area_mm2=0.5),
        ]
        return PhysicalNetlist(
            components=[
                PhysicalComponent(designator="R1", pads=pads[0:2], pin_count=2),
                PhysicalComponent(designator="R2", pads=pads[2:4], pin_count=2),
            ],
            pads=pads,
            warnings=["sample warning"],
        )

    def test_viewer_data_shape(self) -> None:
        data = build_viewer_data(self._netlist(), title="demo", outline=box(0, 0, 30, 30))
        assert data.stats["components"] == 2
        assert data.stats["pads"] == 4
        assert data.stats["nets"] == 2
        assert data.stats["multi_pad_nets"] == 2
        assert set(data.nets) == {"VIN", "GND"}
        assert data.nets["VIN"]["pin_count"] == 2
        assert sorted(data.nets["VIN"]["pins"]) == ["R1.1", "R2.1"]
        assert data.outline is not None and data.outline.endswith("Z")
        assert data.width_mm >= 30.0 and data.height_mm >= 30.0

    def test_rendered_html_is_self_contained(self) -> None:
        html = render_viewer_html(build_viewer_data(self._netlist(), title="demo"))
        assert html.startswith("<!DOCTYPE html>")
        assert "const DATA =" in html
        assert "<svg" in html
        assert html.count("<script") == 1
        assert html.count("</script>") == 1
        # Self-contained: no external resource loads.
        assert "<script src=" not in html
        assert "<link rel=" not in html
        assert "http://" not in html.replace("http://www.w3.org/2000/svg", "")
        assert "https://" not in html

    def test_payload_is_valid_json_and_complete(self) -> None:
        html = render_viewer_html(build_viewer_data(self._netlist(), title="demo"))
        start = html.index("const DATA = ") + len("const DATA = ")
        end = html.index(";\n", start)
        payload = json.loads(html[start:end].replace("<\\/", "</"))
        assert len(payload["pads"]) == 4
        assert len(payload["nets"]) == 2
        # Every listed net member must be a real pad coordinate.
        for _name, info in payload["nets"].items():
            assert info["members"]
            for member in info["members"]:
                assert any(
                    abs(pad["x"] - member["x"]) < 1e-6 and abs(pad["y"] - member["y"]) < 1e-6
                    for pad in payload["pads"]
                )

    def test_click_highlight_hook_present(self) -> None:
        html = render_viewer_html(build_viewer_data(self._netlist()))
        # The interaction contract: pads carry their net, and the highlight function exists.
        assert "el.dataset.net = pad.net" in html
        assert "function highlightNet(net)" in html
        assert "selectPad" in html and "selectNet" in html
        assert "pad.selected" in html

    def test_escapes_script_terminator(self) -> None:
        netlist = self._netlist()
        netlist.warnings.append("</script><script>alert(1)</script>")
        html = render_viewer_html(build_viewer_data(netlist))
        assert html.count("</script>") == 1

    def test_writes_file(self, tmp_path: Path) -> None:
        path = write_viewer(build_viewer_data(self._netlist()), tmp_path / "v.html")
        assert path.exists()
        assert path.suffix == ".html"
        assert path.stat().st_size > 5_000

    @needs_real_package
    def test_real_viewer_contains_every_pad(self, tmp_path: Path) -> None:
        package = discover_package(REAL_EXPORT)
        result = reconstruct_from_package(package, build_geometry=False)
        data = build_viewer_data(result.netlist, title="555")
        path = write_viewer(data, tmp_path / "555.html")
        html = path.read_text(encoding="utf-8")
        start = html.index("const DATA = ") + len("const DATA = ")
        end = html.index(";\n", start)
        payload = json.loads(html[start:end].replace("<\\/", "</"))
        assert payload["stats"]["pads"] == 87
        assert payload["stats"]["nets"] == 37
        assert len(payload["pads"]) == 87
        # No pad references a net that the payload does not define.
        assert all(pad["net"] in payload["nets"] for pad in payload["pads"] if pad["net"])