"""Locate and understand the files inside a manufacturing package directory.

A "production package" is whatever a fab or an EDA exporter hands you: a folder (or a
zip) containing Gerber layers, Excellon drills, a BOM (CSV/XLSX) and a component
placement list (CPL / pick-and-place).  Names vary wildly between exporters, so this
module classifies files by **content**, not by extension:

* Gerber layers are recognised from ``%FS``/``%MO``/``G04``/``D01`` markers and mapped
  to a role (top copper, bottom copper, outline, drill drawing, masks, silkscreen).
* Excellon drills are recognised from ``M48`` plus ``T<n>C<dia>`` tool tables.
* BOM vs CPL is decided by the header row: a CPL has per-placement coordinates, a BOM
  aggregates quantities per part.
* Excellon vs CSV spoofing is handled: JLCEDA exports ``BOM.csv``/``CPL.csv`` that are
  actually **xlsx (zip) files** with a misleading suffix.

File-name hints are used only to break ties (two BOM candidates, ambiguous layer names),
never to decide whether a file is a Gerber at all.
"""

from __future__ import annotations

import csv
import io
import re
import shutil
import tempfile
import zipfile
from dataclasses import dataclass, field
from enum import Enum
from pathlib import Path
from typing import Any, Iterator, Sequence

__all__ = [
    "LayerRole",
    "PackageFile",
    "ManufacturingPackage",
    "BomEntry",
    "PlacementEntry",
    "PackageIngestError",
    "discover_package",
    "read_tabular",
    "parse_bom",
    "parse_cpl",
    "classify_text",
]


class PackageIngestError(ValueError):
    """Raised when a package cannot be read at all."""


class LayerRole(str, Enum):
    """What a Gerber/drill file is for, independent of its suffix."""

    TOP_COPPER = "top_copper"
    BOTTOM_COPPER = "bottom_copper"
    INNER_COPPER = "inner_copper"
    OUTLINE = "outline"
    DRILL_PLATED = "drill_plated"
    DRILL_NON_PLATED = "drill_non_plated"
    DRILL_UNKNOWN = "drill_unknown"
    TOP_SILK = "top_silkscreen"
    BOTTOM_SILK = "bottom_silkscreen"
    TOP_MASK = "top_soldermask"
    BOTTOM_MASK = "bottom_soldermask"
    TOP_PASTE = "top_paste"
    BOTTOM_PASTE = "bottom_paste"
    DRILL_DRAWING = "drill_drawing"
    DOCUMENT = "document"
    UNKNOWN = "unknown"

    @property
    def is_copper(self) -> bool:
        return self in {
            LayerRole.TOP_COPPER,
            LayerRole.BOTTOM_COPPER,
            LayerRole.INNER_COPPER,
        }

    @property
    def is_drill(self) -> bool:
        return self in {
            LayerRole.DRILL_PLATED,
            LayerRole.DRILL_NON_PLATED,
            LayerRole.DRILL_UNKNOWN,
        }


_SUFFIX_ROLE = {
    ".gtl": LayerRole.TOP_COPPER,
    ".gbl": LayerRole.BOTTOM_COPPER,
    ".gko": LayerRole.OUTLINE,
    ".gml": LayerRole.OUTLINE,
    ".gm1": LayerRole.OUTLINE,
    ".gto": LayerRole.TOP_SILK,
    ".gbo": LayerRole.BOTTOM_SILK,
    ".gts": LayerRole.TOP_MASK,
    ".gbs": LayerRole.BOTTOM_MASK,
    ".gtp": LayerRole.TOP_PASTE,
    ".gbp": LayerRole.BOTTOM_PASTE,
    ".gdd": LayerRole.DRILL_DRAWING,
    ".gdl": LayerRole.DOCUMENT,
    ".drl": LayerRole.DRILL_UNKNOWN,
    ".xln": LayerRole.DRILL_UNKNOWN,
    ".nc": LayerRole.DRILL_UNKNOWN,
    ".ncd": LayerRole.DRILL_UNKNOWN,
}

#: Name fragments that identify a layer when the suffix is generic (`.G1`, `.txt`, ...).
_NAME_HINT_ROLE: tuple[tuple[tuple[str, ...], LayerRole], ...] = (
    (("outline", "edge", "board outline", "boardoutline", "gko", "profile"), LayerRole.OUTLINE),
    (("toplayer", "top layer", "topcopper", "top copper", "f_cu", "gtl"), LayerRole.TOP_COPPER),
    (
        ("bottomlayer", "bottom layer", "bottomcopper", "bottom copper", "b_cu", "gbl"),
        LayerRole.BOTTOM_COPPER,
    ),
    (("topsilkscreen", "top silk", "topoverlay", "f_silk", "gto"), LayerRole.TOP_SILK),
    (("bottomsilkscreen", "bottom silk", "bottomoverlay", "b_silk", "gbo"), LayerRole.BOTTOM_SILK),
    (("topsoldermask", "top mask", "f_mask", "gts"), LayerRole.TOP_MASK),
    (("bottomsoldermask", "bottom mask", "b_mask", "gbs"), LayerRole.BOTTOM_MASK),
    (("toppastemask", "top paste", "f_paste", "gtp"), LayerRole.TOP_PASTE),
    (("bottompastemask", "bottom paste", "b_paste", "gbp"), LayerRole.BOTTOM_PASTE),
    (("drilldrawing", "drill drawing", "gdd"), LayerRole.DRILL_DRAWING),
)

_CPL_HEADER_TOKENS = ("mid x", "mid y", "ref x", "ref y", "rotation", "layer", "designator")
_BOM_HEADER_TOKENS = ("quantity", "qty", "designator", "footprint", "supplier part")

_DRILL_MARKER_RE = re.compile(r"\bM48\b")
_GERBER_MARKER_RE = re.compile(r"%FS|%MO|^G04|D0[123]|\bG36\b", re.MULTILINE | re.IGNORECASE)
_EXCELLON_TOOL_RE = re.compile(r"^T(\d+)C([0-9.]+)", re.MULTILINE)


@dataclass
class PackageFile:
    """One classified file inside the package."""

    path: Path
    role: LayerRole
    kind: str  # "gerber" | "drill" | "table" | "other"
    encoding: str = "utf-8"
    notes: list[str] = field(default_factory=list)

    @property
    def name(self) -> str:
        return self.path.name

    def read_text(self) -> str:
        return self.path.read_text(encoding=self.encoding, errors="replace")

    def to_dict(self) -> dict[str, Any]:
        return {
            "name": self.name,
            "role": self.role.value,
            "kind": self.kind,
            "size": self.path.stat().st_size,
            "notes": list(self.notes),
        }


@dataclass
class BomEntry:
    """One BOM line (already expanded to a single designator)."""

    designator: str
    quantity: int = 1
    comment: str = ""
    footprint: str = ""
    value: str = ""
    manufacturer_part: str = ""
    manufacturer: str = ""
    supplier_part: str = ""
    supplier: str = ""
    props: dict[str, str] = field(default_factory=dict)

    def to_dict(self) -> dict[str, Any]:
        return {
            "designator": self.designator,
            "quantity": self.quantity,
            "comment": self.comment,
            "footprint": self.footprint,
            "value": self.value,
            "manufacturer_part": self.manufacturer_part,
            "manufacturer": self.manufacturer,
            "supplier_part": self.supplier_part,
            "supplier": self.supplier,
        }


@dataclass
class PlacementEntry:
    """One component placement: position in mm, rotation in degrees, side T/B.

    ``mid_x``/``mid_y`` is the footprint's geometric centre (the mid point the exporter
    reports); ``ref_x``/``ref_y`` is the designator text anchor and is **not** used for
    alignment because text offsets are arbitrary.  ``pad_x``/``pad_y`` is the position of
    the first pad, which is useful as a cross-check.
    """

    designator: str
    mid_x: float
    mid_y: float
    rotation_deg: float = 0.0
    side: str = "T"  # "T" top, "B" bottom
    footprint: str = ""
    device: str = ""
    comment: str = ""
    value: str = ""
    pins: int = 0
    ref_x: float | None = None
    ref_y: float | None = None
    pad_x: float | None = None
    pad_y: float | None = None
    smd: bool | None = None
    props: dict[str, str] = field(default_factory=dict)

    @property
    def is_top(self) -> bool:
        return self.side.upper().startswith("T")

    def to_dict(self) -> dict[str, Any]:
        payload: dict[str, Any] = {
            "designator": self.designator,
            "mid_x": round(self.mid_x, 6),
            "mid_y": round(self.mid_y, 6),
            "rotation_deg": round(self.rotation_deg, 4),
            "side": self.side,
            "footprint": self.footprint,
            "device": self.device,
            "pins": self.pins,
        }
        for key in ("ref_x", "ref_y", "pad_x", "pad_y"):
            value = getattr(self, key)
            if value is not None:
                payload[key] = round(value, 6)
        return payload


@dataclass
class ManufacturingPackage:
    """A classified, parsed manufacturing package."""

    root: Path
    files: list[PackageFile] = field(default_factory=list)
    bom: list[BomEntry] = field(default_factory=list)
    placements: list[PlacementEntry] = field(default_factory=list)
    warnings: list[str] = field(default_factory=list)
    metadata: dict[str, Any] = field(default_factory=dict)
    #: Which archive each extracted directory came from, so a caller can read a sibling
    #: file (the flying-probe report) from *the archive it actually belongs to*.
    archive_map: dict[Path, Path] = field(default_factory=dict)
    #: Scratch directories this package owns; removed by :meth:`close`.
    temp_dirs: list[Path] = field(default_factory=list)
    #: Live finalizers for ``temp_dirs``.  A ``weakref.finalize`` object removes itself from
    #: the registry as soon as it is garbage-collected, so it must be kept referenced here
    #: for the cleanup to run at all.
    _finalizers: list[Any] = field(default_factory=list, init=False, repr=False)

    def __post_init__(self) -> None:
        self._register_finalizers()

    def _register_finalizers(self) -> None:
        """Ensure scratch directories are removed even if ``close()`` is never called.

        ``weakref.finalize`` is used rather than ``__del__`` so the cleanup also runs when a
        caller drops the package inside a test that never closes it.  The finalizer objects
        must be retained on the instance — an unheld ``finalize`` is collected immediately
        and would silently never fire — and they are registered *after* the archive walk,
        because that walk is what fills ``temp_dirs``.
        """
        import weakref

        for finalizer in self._finalizers:
            finalizer.detach()
        self._finalizers = [
            weakref.finalize(self, _remove_tree, directory) for directory in self.temp_dirs
        ]

    def close(self) -> None:
        """Delete any scratch directories this package extracted into."""
        while self.temp_dirs:
            _remove_tree(self.temp_dirs.pop())
        for finalizer in self._finalizers:
            finalizer.detach()
        self._finalizers = []

    def __enter__(self) -> "ManufacturingPackage":
        return self

    def __exit__(self, *exc_info: object) -> None:
        self.close()

    def by_role(self, role: LayerRole) -> list[PackageFile]:
        return [item for item in self.files if item.role is role]

    def first(self, role: LayerRole) -> PackageFile | None:
        found = self.by_role(role)
        return found[0] if found else None

    def require(self, role: LayerRole) -> PackageFile:
        found = self.first(role)
        if found is None:
            raise PackageIngestError(f"package {self.root} is missing a {role.value} file")
        return found

    def copper_files(self) -> list[PackageFile]:
        return [item for item in self.files if item.role.is_copper]

    def drill_files(self) -> list[PackageFile]:
        return [item for item in self.files if item.role.is_drill]

    def designators(self) -> set[str]:
        return {placement.designator for placement in self.placements}

    def geometry_packages(self) -> list[dict[str, Any]]:
        """Group the Gerber/drill files by their containing directory.

        Exporters frequently ship several complete geometry sets side by side (a plain
        export plus renamed copies, possibly of a *different* board), and the file names
        repeat across them.  Each directory is therefore one candidate geometry package,
        returned top-copper-last so the caller can try them all.
        """
        groups: dict[Path, list[PackageFile]] = {}
        for item in self.files:
            if item.kind not in {"gerber", "drill"}:
                continue
            groups.setdefault(item.path.parent, []).append(item)

        packages: list[dict[str, Any]] = []
        for directory, members in sorted(groups.items(), key=lambda kv: str(kv[0])):
            top = next((m for m in members if m.role is LayerRole.TOP_COPPER), None)
            bottom = next((m for m in members if m.role is LayerRole.BOTTOM_COPPER), None)
            outline = next((m for m in members if m.role is LayerRole.OUTLINE), None)
            if top is None and outline is None:
                continue
            packages.append(
                {
                    "directory": directory,
                    "top_copper": top.path if top else None,
                    "bottom_copper": bottom.path if bottom else None,
                    "outline": outline.path if outline else None,
                    "drills": [m for m in members if m.role.is_drill],
                    "files": members,
                }
            )
        return packages

    def pick_geometry_package(self) -> tuple[Path, Path | None, Path | None]:
        """Choose the most self-consistent geometry set in the package.

        A renamed copy of a *different* board is a real hazard: it has the same file names
        and a plausible outline, but the placements fall outside it.  Two independent
        signals are scored, because outline containment alone cannot separate candidates
        whose outlines are identical:

        1. how many placement points the outline contains;
        2. how many copper pads actually touch a trace on the top layer — a Gerber set whose
           tracks live in a different coordinate frame from its own pads is internally
           inconsistent and cannot yield a trustworthy physical netlist.

        Returns ``(top_copper, bottom_copper, outline)`` for the best-scoring set.
        """
        candidates = self.geometry_packages()
        if not candidates:
            raise PackageIngestError(f"package {self.root} has no Gerber geometry")
        if len(candidates) == 1:
            chosen = candidates[0]
            return (chosen["top_copper"], chosen["bottom_copper"], chosen["outline"])

        best_key = (-1, -1.0)
        best = candidates[0]
        for candidate in candidates:
            containment = self._containment_score(candidate["outline"])
            connectivity = self._track_pad_consistency(candidate["top_copper"])
            key = (containment, connectivity)
            if key > best_key:
                best_key = key
                best = candidate
        return (best["top_copper"], best["bottom_copper"], best["outline"])

    def _track_pad_consistency(self, top_path: Path | None) -> float:
        """Fraction of top-layer pads that have a trace passing within 1 mm.

        This is the internal-consistency test: on a real board most pads are trace-connected
        on the top layer or reached by a via, so a healthy layer scores high.  A layer whose
        tracks were exported in a different frame scores low, and picking it would weld the
        whole board into a single copper island.
        """
        if top_path is None:
            return -1.0
        from eda_core.geometry.gerber_parser import parse_gerber_file
        from shapely.geometry import Point
        from shapely.strtree import STRtree

        layer = parse_gerber_file(top_path)
        if not layer.flashes:
            return -1.0
        if not layer.strokes:
            return 0.0
        tree = STRtree([line for _code, _width, line in layer.strokes])
        hits = sum(
            1
            for _code, x, y, _geometry in layer.flashes
            if len(tree.query(Point(x, y).buffer(1.0))) > 0
        )
        return hits / len(layer.flashes)

    def _containment_score(self, outline_path: Path | None) -> int:
        """How many placements fall inside ``outline_path``'s bounding box."""
        if outline_path is None:
            return -1
        from eda_core.geometry.gerber_parser import parse_gerber_file

        layer = parse_gerber_file(outline_path)
        outline = layer.centerline_outline() or layer.outline_polygon()
        if outline is None or outline.is_empty:
            return -1
        minx, miny, maxx, maxy = outline.bounds
        score = 0
        for placement in self.placements:
            if minx <= placement.mid_x <= maxx and miny <= placement.mid_y <= maxy:
                score += 1
        return score

    def all_geometry_packages(self) -> list[tuple[Path | None, Path | None, Path | None]]:
        """Every candidate geometry set as ``(top, bottom, outline)`` tuples."""
        return [
            (item["top_copper"], item["bottom_copper"], item["outline"])
            for item in self.geometry_packages()
        ]

    def bom_lookup(self) -> dict[str, BomEntry]:
        return {entry.designator: entry for entry in self.bom}

    def placement_lookup(self) -> dict[str, PlacementEntry]:
        return {placement.designator: placement for placement in self.placements}

    def summary(self) -> str:
        roles: dict[str, int] = {}
        for item in self.files:
            roles[item.role.value] = roles.get(item.role.value, 0) + 1
        return (
            f"{len(self.files)} file(s), {len(self.bom)} BOM line(s), "
            f"{len(self.placements)} placement(s), roles={roles}"
        )

    def to_dict(self) -> dict[str, Any]:
        return {
            "root": str(self.root).replace("\\", "/"),
            "files": [item.to_dict() for item in self.files],
            "bom_count": len(self.bom),
            "placement_count": len(self.placements),
            "warnings": list(self.warnings),
            "metadata": dict(self.metadata),
        }


# ---------------------------------------------------------------------------
# Content sniffing
# ---------------------------------------------------------------------------


def _looks_like_gerber(text: str) -> bool:
    head = text[:4000]
    if _DRILL_MARKER_RE.search(head) and not re.search(r"%FS", head):
        return False
    return bool(_GERBER_MARKER_RE.search(head)) and bool(
        re.search(r"%FS|%MO", head)
    )


def _looks_like_excellon(text: str) -> bool:
    head = text[:4000]
    return bool(_DRILL_MARKER_RE.search(head)) or bool(_EXCELLON_TOOL_RE.search(head))


def _excellon_plating(text: str) -> LayerRole:
    upper = text[:2000].upper()
    if "TYPE=NON_PLATED" in upper or "TYPE=NONPLATED" in upper or "NON-PLATED" in upper:
        return LayerRole.DRILL_NON_PLATED
    if "TYPE=PLATED" in upper or "PLATED" in upper and "NON-PLATED" not in upper:
        return LayerRole.DRILL_PLATED
    return LayerRole.DRILL_UNKNOWN


def _role_from_name(name: str) -> LayerRole | None:
    lowered = name.lower()
    for hints, role in _NAME_HINT_ROLE:
        if any(hint in lowered for hint in hints):
            return role
    return None


def classify_text(text: str, *, name: str = "") -> tuple[LayerRole, str]:
    """Classify one file's text as ``(role, kind)``.

    Content decides; the file name only supplies a role when the content is a Gerber and
    the suffix is missing or generic, and to disambiguate top/bottom for suffixes that
    carry no side information.
    """
    lowered = name.lower()
    suffix = Path(lowered).suffix

    if _looks_like_excellon(text) and not _looks_like_gerber(text):
        return _excellon_plating(text), "drill"

    if _looks_like_gerber(text):
        role = _SUFFIX_ROLE.get(suffix)
        if role is None:
            role = _role_from_name(name) or LayerRole.UNKNOWN
        elif role.is_drill or role is LayerRole.DRILL_UNKNOWN:
            role = _role_from_name(name) or LayerRole.UNKNOWN
        return role, "gerber"

    # Not a geometry file: it may be a placement table or a BOM.  The strict table rules
    # are reused here so classification and parsing can never disagree about a file.
    header = _table_header(text)
    if header:
        kind = _table_kind_from_header(header)
        if kind is not None:
            return LayerRole.UNKNOWN, kind
    return LayerRole.UNKNOWN, "other"


def _table_header(text: str, *, max_lines: int = 20) -> list[str]:
    """Return the first row of a CSV-like table, or ``[]`` if there is none."""
    for line in text.splitlines()[:max_lines]:
        stripped = line.strip()
        if not stripped:
            continue
        lowered = stripped.lower()
        if lowered.startswith(("#", ";", "%", "g04", "m48")):
            continue
        # A header must have at least two comma/semicolon/tab separated cells.
        for delimiter in (",", ";", "\t"):
            if delimiter in stripped:
                cells = next(csv.reader([stripped], delimiter=delimiter))
                cells = [cell.strip() for cell in cells if cell.strip()]
                if len(cells) >= 2:
                    return cells
        return []
    return []


# ---------------------------------------------------------------------------
# Tabular reading (CSV, TSV, and xlsx-with-a-csv-suffix)
# ---------------------------------------------------------------------------


def _read_zip_rows(path: Path) -> list[list[str]] | None:
    """Read an xlsx workbook, or return ``None`` when ``path`` is not a zip.

    JLCEDA exports the BOM and CPL as xlsx workbooks named ``BOM.csv`` / ``CPL.csv``.
    openpyxl validates by *file extension* and refuses a workbook whose name ends in
    ``.csv``, so a workbook is opened from an in-memory stream instead of the path: the
    container is what matters, not the misleading suffix.
    """
    try:
        with zipfile.ZipFile(path) as archive:
            members = archive.namelist()
            if "xl/workbook.xml" not in members:
                return None
            payload = path.read_bytes()
    except (zipfile.BadZipFile, OSError):
        return None
    import io

    import openpyxl

    workbook = openpyxl.load_workbook(io.BytesIO(payload), data_only=True, read_only=True)
    try:
        sheet = workbook.active
        rows: list[list[str]] = []
        for row in sheet.iter_rows(values_only=True):
            rows.append(["" if cell is None else str(cell).strip() for cell in row])
        return rows
    finally:
        workbook.close()


def read_tabular(path: Path) -> list[list[str]]:
    """Read a table from ``path``, transparently handling xlsx content in a .csv file."""
    zip_rows = _read_zip_rows(path)
    if zip_rows is not None:
        return zip_rows
    text = path.read_text(encoding="utf-8-sig", errors="replace")
    first_line = next((line for line in text.splitlines() if line.strip()), "")
    delimiter = ","
    for candidate in ("\t", ";", ","):
        if candidate in first_line:
            delimiter = candidate
            break
    return [list(row) for row in csv.reader(io.StringIO(text), delimiter=delimiter)]


def _header_index(rows: Sequence[Sequence[str]]) -> int:
    """Index of the header row: the first row with >= 3 non-empty cells."""
    for index, row in enumerate(rows):
        cells = [cell for cell in row if str(cell).strip()]
        if len(cells) >= 3:
            return index
    raise PackageIngestError("table has no header row with at least three columns")


def _normalise_header(cell: str) -> str:
    return re.sub(r"[^a-z0-9]+", " ", str(cell).strip().lower()).strip()


def _find_column(header: Sequence[str], *names: str) -> int | None:
    """Find a column index by exact-then-substring match on normalised header names."""
    normalised = [_normalise_header(cell) for cell in header]
    for name in names:
        wanted = _normalise_header(name)
        for index, cell in enumerate(normalised):
            if cell == wanted:
                return index
        for index, cell in enumerate(normalised):
            if wanted and wanted in cell:
                return index
    return None


def _cell(row: Sequence[str], index: int | None) -> str:
    if index is None or index >= len(row):
        return ""
    return str(row[index]).strip()


_NUMBER_RE = re.compile(r"[-+]?[0-9]*\.?[0-9]+")


def parse_length_mm(raw: str) -> float | None:
    """Parse a length that may carry a unit suffix (``"66mm"``, ``"2598.4mil"``)."""
    text = str(raw or "").strip().lower().replace(",", "")
    if not text:
        return None
    multiplier = 1.0
    if text.endswith("mil"):
        multiplier = 0.0254
        text = text[:-3]
    elif text.endswith("inch") or text.endswith("in"):
        multiplier = 25.4
        text = re.sub(r"(inch|in)$", "", text)
    elif text.endswith("mm"):
        text = text[:-2]
    elif text.endswith("cm"):
        multiplier = 10.0
        text = text[:-2]
    match = _NUMBER_RE.search(text)
    if not match:
        return None
    return float(match.group(0)) * multiplier


# ---------------------------------------------------------------------------
# BOM
# ---------------------------------------------------------------------------


def _split_designators(raw: str) -> list[str]:
    """Expand a designator cell like ``"C5,C6"`` or ``"R1-R4"`` into individual refs."""
    text = str(raw or "").strip()
    if not text:
        return []
    parts = re.split(r"[,;/\s]+", text)
    out: list[str] = []
    for part in parts:
        part = part.strip()
        if not part:
            continue
        range_match = re.fullmatch(r"([A-Za-z]+)(\d+)\s*[-~]\s*([A-Za-z]*)(\d+)", part)
        if range_match:
            prefix, start, prefix2, end = range_match.groups()
            if prefix2 and prefix2.upper() != prefix.upper():
                out.append(part)
                continue
            first, last = int(start), int(end)
            step = 1 if last >= first else -1
            width = max(len(start), len(end))
            for number in range(first, last + step, step):
                out.append(f"{prefix.upper()}{number:0{width}d}")
            continue
        out.append(part.upper())
    return out


def parse_bom(rows: Sequence[Sequence[str]], *, source: str = "") -> list[BomEntry]:
    """Parse a BOM table into one :class:`BomEntry` per designator."""
    if not rows:
        return []
    header_index = _header_index(rows)
    header = list(rows[header_index])
    index_designator = _find_column(header, "designator", "reference", "refdes", "part reference")
    if index_designator is None:
        raise PackageIngestError(f"BOM has no designator column (source={source!r})")
    index_quantity = _find_column(header, "quantity", "qty", "amount", "count")
    index_comment = _find_column(header, "comment")
    index_footprint = _find_column(header, "footprint", "package")
    index_value = _find_column(header, "value")
    index_mpn = _find_column(header, "manufacturer part", "mpn", "manufacturer part number")
    index_manufacturer = _find_column(header, "manufacturer")
    index_supplier_part = _find_column(header, "supplier part", "lcsc part", "lcsc", "supplier part number")
    index_supplier = _find_column(header, "supplier")

    entries: list[BomEntry] = []
    for row in rows[header_index + 1 :]:
        if not any(str(cell).strip() for cell in row):
            continue  # blank spacer row
        designators = _split_designators(_cell(row, index_designator))
        if not designators:
            continue
        quantity = 1
        raw_quantity = _cell(row, index_quantity)
        if raw_quantity:
            try:
                quantity = int(float(raw_quantity))
            except ValueError:
                quantity = len(designators)
        for designator in designators:
            entries.append(
                BomEntry(
                    designator=designator,
                    quantity=quantity,
                    comment=_cell(row, index_comment),
                    footprint=_cell(row, index_footprint),
                    value=_cell(row, index_value) or _cell(row, index_comment),
                    manufacturer_part=_cell(row, index_mpn),
                    manufacturer=_cell(row, index_manufacturer),
                    supplier_part=_cell(row, index_supplier_part),
                    supplier=_cell(row, index_supplier),
                    props={
                        _normalise_header(cell): _cell(row, position)
                        for position, cell in enumerate(header)
                        if _cell(row, position)
                    },
                )
            )
    return entries


# ---------------------------------------------------------------------------
# CPL / placement
# ---------------------------------------------------------------------------


def parse_cpl(rows: Sequence[Sequence[str]], *, source: str = "") -> list[PlacementEntry]:
    """Parse a placement table into :class:`PlacementEntry` objects (mm, degrees)."""
    if not rows:
        return []
    header_index = _header_index(rows)
    header = list(rows[header_index])
    index_designator = _find_column(header, "designator", "reference", "refdes", "part")
    index_mid_x = _find_column(header, "mid x", "center x", "centre x", "posx", "pos x")
    index_mid_y = _find_column(header, "mid y", "center y", "centre y", "posy", "pos y")
    if index_designator is None or index_mid_x is None or index_mid_y is None:
        raise PackageIngestError(
            f"CPL needs designator and mid X/mid Y columns (source={source!r})"
        )
    index_ref_x = _find_column(header, "ref x")
    index_ref_y = _find_column(header, "ref y")
    index_pad_x = _find_column(header, "pad x")
    index_pad_y = _find_column(header, "pad y")
    index_rotation = _find_column(header, "rotation", "angle")
    index_layer = _find_column(header, "layer", "side")
    index_footprint = _find_column(header, "footprint", "package")
    index_device = _find_column(header, "device")
    index_pins = _find_column(header, "pins", "pin count")
    index_comment = _find_column(header, "comment")
    index_value = _find_column(header, "value")
    index_smd = _find_column(header, "smd")

    placements: list[PlacementEntry] = []
    for row in rows[header_index + 1 :]:
        designator = _cell(row, index_designator).upper()
        if not designator:
            continue
        mid_x = parse_length_mm(_cell(row, index_mid_x))
        mid_y = parse_length_mm(_cell(row, index_mid_y))
        if mid_x is None or mid_y is None:
            continue  # a totals/summary row rather than a placement
        rotation = parse_length_mm(_cell(row, index_rotation)) or 0.0
        side_raw = _cell(row, index_layer).upper()
        side = "B" if side_raw.startswith("B") else "T"
        pins = 0
        raw_pins = _cell(row, index_pins)
        if raw_pins:
            try:
                pins = int(float(raw_pins))
            except ValueError:
                pins = 0
        smd_raw = _cell(row, index_smd).lower()
        smd = True if smd_raw in {"yes", "true", "1", "y"} else (
            False if smd_raw in {"no", "false", "0", "n"} else None
        )
        placements.append(
            PlacementEntry(
                designator=designator,
                mid_x=mid_x,
                mid_y=mid_y,
                rotation_deg=rotation,
                side=side,
                footprint=_cell(row, index_footprint),
                device=_cell(row, index_device),
                comment=_cell(row, index_comment),
                value=_cell(row, index_value) or _cell(row, index_comment),
                pins=pins,
                ref_x=parse_length_mm(_cell(row, index_ref_x)),
                ref_y=parse_length_mm(_cell(row, index_ref_y)),
                pad_x=parse_length_mm(_cell(row, index_pad_x)),
                pad_y=parse_length_mm(_cell(row, index_pad_y)),
                smd=smd,
                props={
                    _normalise_header(cell): _cell(row, position)
                    for position, cell in enumerate(header)
                    if _cell(row, position)
                },
            )
        )
    return placements


# ---------------------------------------------------------------------------
# Package discovery
# ---------------------------------------------------------------------------


def _try_read_table(path: Path, *, max_rows: int = 5000) -> list[list[str]] | None:
    """Read ``path`` as a spatial table, or return ``None`` when it is not one.

    Only containers that are certainly tables are read here: an xlsx (zip) workbook, or a
    text/CSV file whose first row has >= 2 cells *and* whose header looks like a BOM or
    placement table.  Gerber and Excellon must never be parsed as tables.
    """
    with open(path, "rb") as handle:
        head = handle.read(4)
    if head[:2] == b"PK":
        try:
            rows = _read_zip_rows(path)
        except Exception:  # noqa: BLE001 - not a workbook we can read
            return None
        return rows[:max_rows] if rows else None

    if path.suffix.lower() in _GEOMETRY_SUFFIXES:
        return None  # geometry is classified from its text markers later
    try:
        text = path.read_text(encoding="utf-8", errors="replace")
    except OSError:
        return None
    if not text.strip() or text.lstrip()[:1] in ("%", "{"):
        return None
    header = _table_header(text)
    if len(header) < 2:
        return None
    normalised = [_normalise_header(cell) for cell in header]
    joined = " ".join(normalised)
    coordinate_signal = any(
        token in joined
        for token in ("mid x", "mid y", "center x", "center y", "pos x", "pos y", "ref x", "ref y")
    )
    aggregate_signal = any(token in joined for token in _BOM_HEADER_TOKENS)
    if not (coordinate_signal or aggregate_signal):
        return None
    from io import StringIO

    first_line = next((line for line in text.splitlines() if line.strip()), "")
    delimiter = "," 
    for candidate in ("\t", ";", ","):
        if candidate in first_line:
            delimiter = candidate
            break
    return [list(row) for row in csv.reader(StringIO(text), delimiter=delimiter)][:max_rows]


def _table_kind(rows: Sequence[Sequence[str]]) -> str | None:
    """Decide whether table ``rows`` is a BOM or a placement table (or neither)."""
    try:
        header = list(rows[_header_index(rows)])
    except PackageIngestError:
        return None
    return _table_kind_from_header(header)


def _table_kind_from_header(header: Sequence[str]) -> str | None:
    """Classify a table from its header row alone.

    A placement table is identified by **coordinate columns** (mid X/Y, necessarily
    together) — not by "designator", which every BOM also has.  A BOM is identified by
    aggregation columns (quantity/footprint/supplier part).  Coordinates win when both
    signals appear, because a placement table that also carries a quantity column is
    still a placement table.
    """
    normalised = [_normalise_header(cell) for cell in header]
    joined = " ".join(normalised)

    def has_pair(first: str, second: str) -> bool:
        return _find_column(header, first) is not None and _find_column(header, second) is not None

    if has_pair("mid x", "mid y") or has_pair("center x", "center y") or has_pair("posx", "posy"):
        return "table:placement"
    if _find_column(header, "designator", "reference", "refdes") is None:
        return None
    if any(token in joined for token in _BOM_HEADER_TOKENS):
        return "table:bom"
    # A designator-only table with neither coordinates nor aggregation columns is ambiguous.
    return None


_GEOMETRY_SUFFIXES = frozenset(
    {
        ".gko", ".gml", ".gm1", ".gtl", ".gbl", ".gto", ".gbo", ".gts", ".gbs",
        ".gtp", ".gbp", ".gdd", ".gdl", ".gbr", ".drl", ".xln", ".nc", ".ncd",
    }
)


def _remove_tree(path: Path) -> None:
    """Best-effort recursive delete of a scratch directory."""
    try:
        shutil.rmtree(path, ignore_errors=True)
    except OSError:  # pragma: no cover - defensive only
        pass


def _package_files(
    root: Path,
    *,
    temp_dirs: list[Path],
    archive_map: dict[Path, Path],
    seen_archives: set[Path] | None = None,
) -> Iterator[Path]:
    """Yield every candidate file, descending once into each archive.

    Exporters commonly hand over a folder with the geometry *inside* a zip
    (``gerber.zip``) while the BOM/CPL sit beside it as loose files, so archives are
    recognized as package containers rather than skipped.

    Archives are extracted into a **scratch directory**, never beside themselves: a
    production package is frequently a read-only drop from a fab, and writing ``gerber/``
    next to ``gerber.zip`` would mutate the user's input.  ``temp_dirs`` collects the
    scratch roots so the package can remove them again, and ``archive_map`` remembers
    which archive produced each extraction directory.

    Files are **not** de-duplicated by name across archives.  Two archives may carry
    identically named layers describing *different* boards (a plain export and a renamed
    copy of a test board), and only the placement-alignment step can tell them apart.
    Collapsing them by name would silently keep whichever archive was walked first.
    """
    seen_archives = set() if seen_archives is None else seen_archives
    for path in _iter_package_candidates(
        root, seen_archives, temp_dirs=temp_dirs, archive_map=archive_map
    ):
        yield path


def _iter_package_candidates(
    root: Path,
    seen_archives: set[Path],
    *,
    temp_dirs: list[Path],
    archive_map: dict[Path, Path],
) -> Iterator[Path]:
    """Walk ``root``, descending once into each archive, skipping non-geometry assets."""
    for path in sorted(root.rglob("*")):
        if not path.is_file():
            continue
        suffix = path.suffix.lower()
        if suffix == ".zip":
            resolved = path.resolve()
            if resolved in seen_archives:
                continue
            seen_archives.add(resolved)
            extracted = _unpack_zip(path, temp_dirs=temp_dirs)
            archive_map[extracted] = path
            yield from _iter_package_candidates(
                extracted,
                seen_archives,
                temp_dirs=temp_dirs,
                archive_map=archive_map,
            )
            continue
        if suffix in {".7z", ".rar", ".png", ".jpg", ".pdf", ".step", ".stp"}:
            continue
        yield path


def discover_package(
    root: str | Path,
    *,
    max_file_bytes: int = 40_000_000,
    keep_temp: bool = False,
) -> ManufacturingPackage:
    """Classify and parse every file in a manufacturing package directory.

    Never fails on an unreadable or unknown file: those land in ``warnings`` so a
    partially-complete package still yields whatever geometry and tables it does have.
    Archives are unpacked into a scratch directory, so ``root`` itself is only ever read.
    """
    root_path = Path(root)
    if not root_path.exists():
        raise PackageIngestError(f"package directory does not exist: {root_path}")
    temp_dirs: list[Path] = []
    archive_map: dict[Path, Path] = {}
    if root_path.is_file():
        # A single zip is a package too: unpack it into scratch space.
        if root_path.suffix.lower() != ".zip":
            raise PackageIngestError(f"not a package directory or zip: {root_path}")
        extracted = _unpack_zip(root_path, temp_dirs=temp_dirs)
        archive_map[extracted] = root_path
        root_path = extracted

    package = ManufacturingPackage(
        root=root_path,
        archive_map=archive_map,
        temp_dirs=temp_dirs,
    )
    bom_candidates: list[tuple[PackageFile, list[list[str]]]] = []
    cpl_candidates: list[tuple[PackageFile, list[list[str]]]] = []

    for path in _package_files(
        root_path, temp_dirs=temp_dirs, archive_map=archive_map
    ):
        if path.stat().st_size > max_file_bytes:
            package.warnings.append(f"skipped oversized file {path.name}")
            continue

        # Spatial tables are recognised from their container before any text decoding:
        # JLCEDA ships .csv-named files that are really xlsx workbooks, so decoding them
        # as text would both corrupt the values and misclassify the table.
        rows = _try_read_table(path)
        if rows is not None:
            kind = _table_kind(rows)
            if kind is None:
                package.warnings.append(f"{path.name} is a table with no recognisable header")
                package.files.append(PackageFile(path=path, role=LayerRole.UNKNOWN, kind="other"))
                continue
            item = PackageFile(path=path, role=LayerRole.UNKNOWN, kind=kind, encoding="xlsx")
            package.files.append(item)
            if kind == "table:bom":
                bom_candidates.append((item, rows))
            else:
                cpl_candidates.append((item, rows))
            continue

        try:
            text = path.read_text(encoding="utf-8", errors="replace")
        except OSError as exc:
            package.warnings.append(f"unreadable file {path.name}: {exc}")
            continue
        role, kind = classify_text(text, name=path.name)
        item = PackageFile(path=path, role=role, kind=kind)
        if "\ufffd" in text[:200]:
            item.notes.append("non-UTF-8 bytes replaced during decoding")
            package.warnings.append(f"{path.name} is not valid UTF-8; decoded lossily")
        package.files.append(item)

    package.bom = _best_bom(bom_candidates, package)
    package.placements = _best_cpl(cpl_candidates, package)

    if not package.copper_files():
        package.warnings.append("no copper Gerber layer found")
    if not package.drill_files():
        package.warnings.append("no Excellon drill file found")
    if package.first(LayerRole.OUTLINE) is None:
        package.warnings.append("no board outline layer found")
    if not package.placements:
        package.warnings.append("no component placement (CPL) table found")
    if not package.bom:
        package.warnings.append("no BOM table found")

    package.metadata["roles"] = {
        role.value: len([item for item in package.files if item.role is role])
        for role in LayerRole
        if any(item.role is role for item in package.files)
    }
    if keep_temp:
        # Record the scratch roots for inspection; ``close()`` still removes them.
        package.metadata["keep_temp"] = True
        package.metadata["temp_dirs"] = [str(item).replace("\\", "/") for item in package.temp_dirs]
    # Register cleanup only now: the archive walk above is what populates ``temp_dirs``.
    package._register_finalizers()
    return package


def _unpack_zip(archive_path: Path, *, temp_dirs: list[Path]) -> Path:
    """Extract a package zip into a fresh scratch directory and return that directory.

    The target is created under ``tempfile.mkdtemp()`` rather than beside the archive:
    a production package is an input, and writing ``<archive>/`` next to it would mutate
    whatever directory the user pointed ``--prod-dir`` at (often read-only).
    """
    target = Path(tempfile.mkdtemp(prefix="circuit-rea-"))
    # Register the root immediately so a failed extraction still gets cleaned up.
    temp_dirs.append(target)
    with zipfile.ZipFile(archive_path) as archive:
        for member in archive.infolist():
            if member.is_dir():
                continue
            # Guard against path traversal from untrusted archives.
            name = Path(member.filename.replace("\\", "/"))
            if name.is_absolute() or ".." in name.parts:
                continue
            destination = target / name
            destination.parent.mkdir(parents=True, exist_ok=True)
            with archive.open(member) as source, open(destination, "wb") as sink:
                sink.write(source.read())
    return target


def _best_bom(
    candidates: Sequence[tuple[PackageFile, list[list[str]]]], package: ManufacturingPackage
) -> list[BomEntry]:
    """Parse the most plausible BOM among the table candidates."""
    best: list[BomEntry] = []
    for item, rows in candidates:
        try:
            entries = parse_bom(rows, source=item.name)
        except PackageIngestError as exc:
            package.warnings.append(f"BOM candidate {item.name} rejected: {exc}")
            continue
        if len(entries) > len(best):
            best = entries
            item.kind = "table:bom"
        item.role = LayerRole.UNKNOWN
    return best


def _best_cpl(
    candidates: Sequence[tuple[PackageFile, list[list[str]]]], package: ManufacturingPackage
) -> list[PlacementEntry]:
    """Parse the most plausible placement table among the table candidates."""
    best: list[PlacementEntry] = []
    for item, rows in candidates:
        try:
            placements = parse_cpl(rows, source=item.name)
        except PackageIngestError as exc:
            package.warnings.append(f"CPL candidate {item.name} rejected: {exc}")
            continue
        if len(placements) > len(best):
            best = placements
            item.kind = "table:placement"
    return best