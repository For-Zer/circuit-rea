"""Tests for the production-package ingest layer.

The real-data tests run against the actual export directory produced by JLCEDA Pro
4.1.126 for the 呼吸灯板-555 project.  That package is a genuinely awkward case and is
therefore valuable as a fixture:

* the geometry sits **inside** several zips (``gerber.zip``, ``555-gerber.zip``,
  ``555-breathing-led-gerber.zip``) while the BOM/CPL sit loose beside them;
* all three zips carry the same layer set, so a naive walk counts every layer 3 times;
* ``BOM.csv`` and ``CPL.csv`` are really **xlsx workbooks** with a misleading suffix, and
  openpyxl refuses to open a workbook whose name ends in ``.csv``.
"""

from __future__ import annotations

import csv
import io
import zipfile
from pathlib import Path

import pytest

from circuit_rea.ingest import (
    LayerRole,
    PackageIngestError,
    classify_text,
    discover_package,
    parse_bom,
    parse_cpl,
    parse_length_mm,
    read_tabular,
)

REAL_EXPORT = Path(
    "C:/Users/Admin/Documents/LCEDA-Pro/projects/呼吸灯板-555/export"
)

needs_real_package = pytest.mark.skipif(
    not REAL_EXPORT.exists(), reason="real 555 export package not present"
)


# ---------------------------------------------------------------------------
# Fixture builders
# ---------------------------------------------------------------------------

GERBER_TOP = """\
G04 Layer: TopLayer*
%FSLAX45Y45*%
%MOMM*%
%ADD10C,0.2*%
G54D10*
G01X0Y0D02*
G01X1000000Y0D01*
M02*
"""

GERBER_BOTTOM = """\
G04 Layer: BottomLayer*
%FSLAX45Y45*%
%MOMM*%
%ADD10C,0.3*%
G54D10*
G01X0Y0D03*
M02*
"""

GERBER_OUTLINE = """\
G04 Layer: BoardOutlineLayer*
%FSLAX45Y45*%
%MOMM*%
%ADD10C,0.2*%
G54D10*
G01X0Y0D02*
G01X5000000Y0D01*
G01X5000000Y5000000D01*
G01X0Y5000000D01*
G01X0Y0D01*
M02*
"""

DRILL_PTH = """\
;TYPE=PLATED
M48
METRIC,LZ
T01C0.60000
%
G05
G90
T01
X10.0Y20.0
M30
"""

DRILL_NPTH = """\
;TYPE=NON_PLATED
M48
METRIC,LZ
T01C3.00000
%
T01
X5.0Y5.0
M30
"""

BOM_CSV = """\
No.,Quantity,Comment,Designator,Footprint,Value,Manufacturer Part,Manufacturer,Supplier Part,Supplier
1,1,1uF,C1,C0402,1uF,CL05A105KA5NQNC,SAMSUNG(三星),C52923,LCSC
2,2,100nF,"C5,C6",C0402,100nF,CL05B104KO5NNNC,SAMSUNG(三星),C1525,LCSC
3,1,10k,R1,R0402,10k,0402WGF1002TCE,UNI-ROYAL(厚声),C25744,LCSC
4,4,1k,"R2-R5",R0402,1k,0402WGF1001TCE,UNI-ROYAL(厚声),C11702,LCSC
"""

CPL_CSV = """\
Designator,Device,Footprint,Mid X,Mid Y,Ref X,Ref Y,Pad X,Pad Y,Pins,Layer,Rotation,SMD,Comment,Value,Type,Supplier,Datasheet
C1,CL05A105KA5NQNC,C0402,66mm,50mm,66mm,50mm,66mm,49.58mm,2,T,90,Yes,1uF,1uF,,LCSC,
C5,CL05B104KO5NNNC,C0402,66mm,12mm,66mm,12mm,66mm,11.58mm,2,T,90,Yes,100nF,100nF,,LCSC,
C6,CL05B104KO5NNNC,C0402,58mm,44mm,58mm,44mm,58mm,43.58mm,2,T,90,Yes,100nF,100nF,,LCSC,
R1,0402WGF1002TCE,R0402,36mm,8.66mm,36mm,8.66mm,36mm,8.24mm,2,T,90,Yes,10k,10k,,LCSC,
R2,0402WGF1001TCE,R0402,25.98mm,8.66mm,25.98mm,8.66mm,25.98mm,8.24mm,2,T,0,Yes,1k,1k,,LCSC,
R3,0402WGF1001TCE,R0402,28.35mm,8.66mm,28.35mm,8.66mm,28.35mm,8.24mm,2,T,0,Yes,1k,1k,,LCSC,
R4,0402WGF1001TCE,R0402,30.71mm,8.66mm,30.71mm,8.66mm,30.71mm,8.24mm,2,T,0,Yes,1k,1k,,LCSC,
R5,0402WGF1001TCE,R0402,9.06mm,11.02mm,9.06mm,11.02mm,9.06mm,10.6mm,2,T,0,Yes,1k,1k,,LCSC,
"""


def build_package(root: Path, *, zipped_geometry: bool = False) -> Path:
    """Write a small but structurally realistic package to ``root``."""
    root.mkdir(parents=True, exist_ok=True)
    layers = {
        "Gerber_TopLayer.GTL": GERBER_TOP,
        "Gerber_BottomLayer.GBL": GERBER_BOTTOM,
        "Gerber_BoardOutlineLayer.GKO": GERBER_OUTLINE,
        "Drill_PTH_Through.DRL": DRILL_PTH,
        "Drill_NPTH_Through.DRL": DRILL_NPTH,
    }
    if zipped_geometry:
        archive = root / "gerber.zip"
        with zipfile.ZipFile(archive, "w") as zf:
            for name, text in layers.items():
                zf.writestr(name, text)
    else:
        for name, text in layers.items():
            (root / name).write_text(text, encoding="utf-8")
    (root / "BOM.csv").write_text(BOM_CSV, encoding="utf-8")
    (root / "CPL.csv").write_text(CPL_CSV, encoding="utf-8")
    return root


@pytest.fixture()
def package_dir(tmp_path: Path) -> Path:
    return build_package(tmp_path / "pkg")


@pytest.fixture()
def zipped_package_dir(tmp_path: Path) -> Path:
    return build_package(tmp_path / "pkg_zip", zipped_geometry=True)


def csv_rows(text: str) -> list[list[str]]:
    """Parse fixture CSV text with a real CSV reader (quoted commas stay one cell)."""
    return [list(row) for row in csv.reader(io.StringIO(text))]


# ---------------------------------------------------------------------------
# Length parsing
# ---------------------------------------------------------------------------


class TestParseLength:
    @pytest.mark.parametrize(
        ("raw", "expected"),
        [
            ("66mm", 66.0),
            ("66", 66.0),
            ("66.5", 66.5),
            ("-12.25", -12.25),
            ("1.5cm", 15.0),
            ("1 inch", 25.4),
            ("1in", 25.4),
            ("100mil", 2.54),
            ("2598.4252mil", pytest.approx(66.0, abs=0.01)),
            (" 66 mm ", 66.0),
            ("", None),
            ("n/a", None),
            (None, None),
        ],
    )
    def test_units(self, raw: str | None, expected: float | None) -> None:
        if expected is None:
            assert parse_length_mm(raw) is None
        else:
            assert parse_length_mm(raw) == expected


# ---------------------------------------------------------------------------
# Content classification
# ---------------------------------------------------------------------------


class TestClassify:
    def test_gerber_top_layer(self) -> None:
        role, kind = classify_text(GERBER_TOP, name="Gerber_TopLayer.GTL")
        assert (role, kind) == (LayerRole.TOP_COPPER, "gerber")

    def test_gerber_bottom_layer(self) -> None:
        role, kind = classify_text(GERBER_BOTTOM, name="Gerber_BottomLayer.GBL")
        assert (role, kind) == (LayerRole.BOTTOM_COPPER, "gerber")

    def test_drill_plating_from_content_not_name(self) -> None:
        role, kind = classify_text(DRILL_PTH, name="whatever.txt")
        assert kind == "drill"
        assert role is LayerRole.DRILL_PLATED
        role, kind = classify_text(DRILL_NPTH, name="another.txt")
        assert role is LayerRole.DRILL_NON_PLATED

    def test_suffix_alone_cannot_claim_a_gerber(self) -> None:
        """A .GTL file whose content is plain text must not be treated as copper."""
        role, kind = classify_text("just some notes\nabout the board\n", name="board.GTL")
        assert kind == "other"
        assert role is LayerRole.UNKNOWN

    def test_name_hint_resolves_generic_suffix(self) -> None:
        role, kind = classify_text(GERBER_OUTLINE, name="myboard_outline.g1")
        assert (role, kind) == (LayerRole.OUTLINE, "gerber")

    def test_bom_and_placement_detected_from_header(self) -> None:
        _, kind_bom = classify_text(BOM_CSV, name="parts.csv")
        assert kind_bom == "table:bom"
        _, kind_cpl = classify_text(CPL_CSV, name="placements.csv")
        assert kind_cpl == "table:placement"

    def test_gerber_is_not_mistaken_for_a_table(self) -> None:
        role, kind = classify_text(GERBER_TOP, name="Gerber_TopLayer.GTL")
        assert kind == "gerber"


# ---------------------------------------------------------------------------
# BOM parsing
# ---------------------------------------------------------------------------


class TestBom:
    def test_parses_rows_and_expands_designators(self) -> None:
        rows = csv_rows(BOM_CSV)
        entries = parse_bom(rows)
        designators = [entry.designator for entry in entries]
        assert designators == ["C1", "C5", "C6", "R1", "R2", "R3", "R4", "R5"]

    def test_fields_are_mapped(self) -> None:
        rows = csv_rows(BOM_CSV)
        entries = {entry.designator: entry for entry in parse_bom(rows)}
        r1 = entries["R1"]
        assert r1.value == "10k"
        assert r1.footprint == "R0402"
        assert r1.manufacturer_part == "0402WGF1002TCE"
        assert r1.supplier_part == "C25744"
        assert r1.manufacturer == "UNI-ROYAL(厚声)"
        assert r1.supplier == "LCSC"

    def test_quoted_comma_designator_list(self) -> None:
        assert {"C5", "C6"} <= {
            entry.designator for entry in parse_bom(csv_rows(BOM_CSV))
        }

    def test_designator_range_expansion(self) -> None:
        header = ["Designator", "Quantity", "Value"]
        entries = parse_bom([header, ["R1-R4", "4", "1k"]])
        assert [entry.designator for entry in entries] == ["R1", "R2", "R3", "R4"]

    def test_blank_spacer_rows_are_skipped(self) -> None:
        header = ["No.", "Quantity", "Designator", "Value"]
        rows = [header, ["1", "1", "R1", "1k"], ["", "", "", ""], ["2", "1", "R2", "2k"]]
        assert [entry.designator for entry in parse_bom(rows)] == ["R1", "R2"]

    def test_missing_designator_column_is_an_error(self) -> None:
        with pytest.raises(PackageIngestError, match="designator"):
            parse_bom([["No.", "Quantity", "Value"], ["1", "1", "1k"]])

    def test_empty_table(self) -> None:
        assert parse_bom([]) == []


# ---------------------------------------------------------------------------
# CPL parsing
# ---------------------------------------------------------------------------


class TestCpl:
    def test_parses_placements_in_mm(self) -> None:
        rows = csv_rows(CPL_CSV)
        placements = {item.designator: item for item in parse_cpl(rows)}
        assert set(placements) >= {"C1", "C5", "C6", "R1", "R2"}
        c1 = placements["C1"]
        assert c1.mid_x == pytest.approx(66.0)
        assert c1.mid_y == pytest.approx(50.0)
        assert c1.rotation_deg == pytest.approx(90.0)
        assert c1.side == "T"
        assert c1.pins == 2
        assert c1.pad_y == pytest.approx(49.58)
        assert c1.footprint == "C0402"
        assert c1.value == "1uF"

    def test_bottom_side_is_recognised(self) -> None:
        header = ["Designator", "Mid X", "Mid Y", "Layer"]
        placements = parse_cpl([header, ["U1", "10mm", "10mm", "B"]])
        assert placements[0].side == "B"
        assert placements[0].is_top is False

    def test_rows_without_coordinates_are_skipped(self) -> None:
        header = ["Designator", "Mid X", "Mid Y"]
        rows = [header, ["U1", "1mm", "2mm"], ["Total", "", "1mm"]]
        assert [item.designator for item in parse_cpl(rows)] == ["U1"]

    def test_missing_mid_columns_is_an_error(self) -> None:
        with pytest.raises(PackageIngestError, match="mid"):
            parse_cpl([["Designator", "Value", "Comment"], ["R1", "1k", "x"]])

    def test_empty_table(self) -> None:
        assert parse_cpl([]) == []


# ---------------------------------------------------------------------------
# Tabular reading
# ---------------------------------------------------------------------------


class TestReadTabular:
    def test_reads_csv(self, tmp_path: Path) -> None:
        path = tmp_path / "t.csv"
        path.write_text("a,b,c\n1,2,3\n", encoding="utf-8")
        assert read_tabular(path)[0] == ["a", "b", "c"]

    def test_reads_tsv(self, tmp_path: Path) -> None:
        path = tmp_path / "t.txt"
        path.write_text("a\tb\tc\n1\t2\t3\n", encoding="utf-8")
        assert read_tabular(path)[0] == ["a", "b", "c"]

    def test_reads_xlsx_content_named_csv(self, tmp_path: Path) -> None:
        """JLCEDA ships real workbooks with a .csv suffix; content must win."""
        import openpyxl

        workbook = openpyxl.Workbook()
        sheet = workbook.active
        sheet.append(["Designator", "Mid X", "Mid Y"])
        sheet.append(["R1", "10mm", "20mm"])
        path = tmp_path / "CPL.csv"  # misleading suffix on purpose
        workbook.save(path)
        rows = read_tabular(path)
        assert rows[0] == ["Designator", "Mid X", "Mid Y"]
        assert rows[1] == ["R1", "10mm", "20mm"]


# ---------------------------------------------------------------------------
# Package discovery
# ---------------------------------------------------------------------------


class TestDiscovery:
    def test_finds_all_roles(self, package_dir: Path) -> None:
        package = discover_package(package_dir)
        assert package.first(LayerRole.TOP_COPPER) is not None
        assert package.first(LayerRole.BOTTOM_COPPER) is not None
        assert package.first(LayerRole.OUTLINE) is not None
        assert package.first(LayerRole.DRILL_PLATED) is not None
        assert package.first(LayerRole.DRILL_NON_PLATED) is not None
        assert len(package.placements) == 8
        assert len(package.bom) == 8
        assert package.warnings == []

    def test_copper_and_drill_accessors(self, package_dir: Path) -> None:
        package = discover_package(package_dir)
        assert {item.role for item in package.copper_files()} == {
            LayerRole.TOP_COPPER,
            LayerRole.BOTTOM_COPPER,
        }
        assert len(package.drill_files()) == 2

    def test_require_raises_for_absent_role(self, package_dir: Path) -> None:
        package = discover_package(package_dir)
        with pytest.raises(PackageIngestError, match="top_soldermask"):
            package.require(LayerRole.TOP_MASK)

    def test_unpacks_geometry_from_zip(self, zipped_package_dir: Path) -> None:
        package = discover_package(zipped_package_dir)
        assert package.first(LayerRole.TOP_COPPER) is not None
        assert len(package.placements) == 8

    def test_multiple_archives_are_kept_as_separate_geometry_sets(self, tmp_path: Path) -> None:
        """Identically named layers in two zips must stay distinguishable.

        Collapsing them by name would silently keep whichever archive was walked first,
        and a renamed copy of a *different* board would then be analysed as if it were the
        real one.  Each archive is its own candidate geometry set instead.
        """
        root = tmp_path / "dup"
        root.mkdir()
        for archive_name in ("gerber.zip", "copy-gerber.zip"):
            with zipfile.ZipFile(root / archive_name, "w") as zf:
                zf.writestr("Gerber_TopLayer.GTL", GERBER_TOP)
                zf.writestr("Gerber_BoardOutlineLayer.GKO", GERBER_OUTLINE)
        (root / "CPL.csv").write_text(CPL_CSV, encoding="utf-8")
        package = discover_package(root)
        assert len(package.by_role(LayerRole.TOP_COPPER)) == 2
        assert len(package.geometry_packages()) == 2

    def test_missing_package_directory_raises(self, tmp_path: Path) -> None:
        with pytest.raises(PackageIngestError, match="does not exist"):
            discover_package(tmp_path / "nope")

    def test_unknown_files_become_warnings_not_failures(self, package_dir: Path) -> None:
        (package_dir / "PCB下单必读.txt").write_text("下单必读说明\n", encoding="utf-8")
        package = discover_package(package_dir)
        assert package.first(LayerRole.TOP_COPPER) is not None
        assert any(item.name == "PCB下单必读.txt" for item in package.files)

    def test_incomplete_package_warns_but_parses(self, tmp_path: Path) -> None:
        root = tmp_path / "partial"
        root.mkdir()
        (root / "Gerber_TopLayer.GTL").write_text(GERBER_TOP, encoding="utf-8")
        package = discover_package(root)
        assert package.first(LayerRole.TOP_COPPER) is not None
        assert any("bottom" in warning for warning in package.warnings) is False
        assert any("placement" in warning for warning in package.warnings)

    def test_summary_and_serialization(self, package_dir: Path) -> None:
        package = discover_package(package_dir)
        assert "BOM line" in package.summary()
        payload = package.to_dict()
        assert payload["bom_count"] == 8
        assert payload["placement_count"] == 8
        assert payload["files"]

    def test_lookups(self, package_dir: Path) -> None:
        package = discover_package(package_dir)
        assert package.bom_lookup()["R1"].value == "10k"
        assert package.placement_lookup()["C1"].mid_x == pytest.approx(66.0)
        assert {"C1", "R1"} <= package.designators()


# ---------------------------------------------------------------------------
# Real package
# ---------------------------------------------------------------------------


@needs_real_package
class TestRealPackage:
    def test_full_package_ingest(self) -> None:
        package = discover_package(REAL_EXPORT)
        assert package.first(LayerRole.TOP_COPPER) is not None
        assert package.first(LayerRole.BOTTOM_COPPER) is not None
        assert package.first(LayerRole.OUTLINE) is not None
        assert len(package.placements) == 26
        assert len(package.bom) == 26

    def test_bom_and_cpl_designators_agree(self) -> None:
        package = discover_package(REAL_EXPORT)
        assert {entry.designator for entry in package.bom} == {
            placement.designator for placement in package.placements
        }

    def test_real_placements_match_the_known_geometry(self) -> None:
        """C1 sits at (66, 50) mm on the top side, rotated 90 degrees."""
        package = discover_package(REAL_EXPORT)
        c1 = package.placement_lookup()["C1"]
        assert c1.mid_x == pytest.approx(66.0)
        assert c1.mid_y == pytest.approx(50.0)
        assert c1.rotation_deg == pytest.approx(90.0)
        assert c1.is_top
        assert c1.pins == 2

    def test_real_bom_fields(self) -> None:
        package = discover_package(REAL_EXPORT)
        r1 = package.bom_lookup()["R1"]
        assert r1.value == "1kΩ"
        assert r1.supplier_part == "C11702"
        assert r1.footprint == "R0402"
        assert r1.manufacturer_part == "0402WGF1001TCE"

    def test_three_gerber_zips_are_distinct_geometry_sets(self) -> None:
        """The real export ships three zips; two are the same board, one a test board."""
        package = discover_package(REAL_EXPORT, keep_temp=True)
        try:
            sets = package.geometry_packages()
            assert len(sets) == 3
            chosen = package.pick_geometry_package()
            assert chosen[0] is not None
            # The chosen set must be one that contains the placements.
            assert package._containment_score(chosen[2]) == len(package.placements)
        finally:
            package.close()

    def test_archives_are_unpacked_into_scratch_not_beside_the_input(self) -> None:
        """A production package is an input: ingesting it must not write next to it."""
        before = {item.name for item in REAL_EXPORT.iterdir()}
        package = discover_package(REAL_EXPORT)
        try:
            after = {item.name for item in REAL_EXPORT.iterdir()}
            assert after == before
            assert package.temp_dirs, "extraction should have used a scratch directory"
            for directory in package.temp_dirs:
                assert REAL_EXPORT.resolve() not in Path(directory).resolve().parents
        finally:
            package.close()

    def test_close_removes_the_scratch_directories(self) -> None:
        package = discover_package(REAL_EXPORT, keep_temp=True)
        directories = [Path(item) for item in package.metadata["temp_dirs"]]
        assert directories
        assert all(item.exists() for item in directories)
        package.close()
        assert not any(item.exists() for item in directories)

    def test_dropping_the_package_also_cleans_up(self) -> None:
        """A caller that forgets ``close()`` must still leave no scratch behind.

        The cleanup is a ``weakref.finalize`` retained on the instance; an unheld finalizer
        is garbage-collected immediately and would silently never run, so this pins both the
        registration and the retention.
        """
        import gc
        import tempfile

        before = {item.name for item in Path(tempfile.gettempdir()).glob("circuit-rea-*")}
        package = discover_package(REAL_EXPORT)
        created = {
            item.name for item in Path(tempfile.gettempdir()).glob("circuit-rea-*")
        } - before
        assert created
        assert package._finalizers and all(item.alive for item in package._finalizers)
        del package
        gc.collect()
        remaining = {
            item.name for item in Path(tempfile.gettempdir()).glob("circuit-rea-*")
        } - before
        assert not remaining

    def test_no_warnings_on_real_package(self) -> None:
        package = discover_package(REAL_EXPORT)
        assert package.warnings == []

    def test_drills_are_classified_by_plating(self) -> None:
        package = discover_package(REAL_EXPORT)
        assert package.first(LayerRole.DRILL_PLATED) is not None
        assert package.first(LayerRole.DRILL_NON_PLATED) is not None
        assert package.first(LayerRole.DRILL_PLATED).path.name == "Drill_PTH_Through.DRL"