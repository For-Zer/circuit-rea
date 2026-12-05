"""Physical netlist construction from a manufacturing package.

The primary authority is **copper geometry**: the top/bottom Gerber layers and the plated
drills say which pads the finished board actually joins, and that answer is available for
*any* package, from any EDA tool, without any proprietary side file.  This is the path the
product ships: production package in, physical netlist out, no design database needed.

JLCEDA additionally embeds a ``FlyingProbeTesting.json`` in its Gerber export.  That file
is used **only** as an optional independent cross-check and as a diagnostic for damaged
packages — never as the source of the reported netlist.  When the two disagree the
disagreement is reported, because a package whose copper and whose fab test data tell
different stories is a damaged export and the user has to know.

Pin numbers are the one thing board data cannot fully give.  Geometry numbers pads by a
documented rule (see :func:`infer_pin_numbers`), refined by the CPL's own pin-1 anchor when
the exporter writes one (``Pad X``/``Pad Y``).  Both paths end in the shared
:class:`eda_core.netlist.NetlistGraph`, so the same connectivity-F1 metric grades the
reconstruction against the project's real netlist.
"""

from __future__ import annotations

import json
import math
import zipfile
from collections import Counter
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any, Iterable, Mapping, Sequence

from eda_core.geometry.connectivity import CopperNet, extract_copper_nets
from eda_core.geometry.gerber_parser import DrillFile, GerberLayer, parse_excellon_file, parse_gerber_file
from eda_core.netlist import (
    ComponentInfo,
    NetlistDiffReport,
    NetlistGraph,
    PinRef,
    compare_pin_net_pairs,
    parse_jlceda_netlist,
)
from shapely.geometry import Point
from shapely.strtree import STRtree

from .cpl_align import (
    AlignTransform,
    AlignmentResult,
    PadTarget,
    align_placements,
    footprint_radius_mm,
)
from .ingest import ManufacturingPackage, PlacementEntry

__all__ = [
    "PhysicalPad",
    "PhysicalComponent",
    "PhysicalNetlist",
    "ReconstructionResult",
    "GeometryNetlistResult",
    "infer_pin_numbers",
    "build_physical_netlist",
    "reconstruct_from_package",
    "score_against_schematic",
    "clip_layer_to_outline",
    "keep_pad_connected_copper",
    "parse_test_point_netlist",
    "build_netlist_from_test_points",
    "align_probe_to_gerber",
    "load_test_point_data",
]

MIN_NET_PADS = 2
_MIL_TO_MM = 0.0254
#: How far a package pin may sit from its component centre, in mm, when the footprint name
#: carries no usable dimensions.  A large connector or a barrel jack is at most ~20 mm
#: across; anything further away belongs to another component.
MAX_PIN_HORIZON_MM = 20.0


# ---------------------------------------------------------------------------
# Models
# ---------------------------------------------------------------------------


@dataclass
class PhysicalPad:
    """One pad on the board, with its owning component once attribution is done."""

    x: float
    y: float
    side: str = "T"
    designator: str | None = None
    pin: str | None = None
    net: str | None = None
    area_mm2: float = 0.0

    @property
    def point(self) -> Point:
        return Point(self.x, self.y)

    @property
    def ref(self) -> PinRef | None:
        if self.designator and self.pin:
            return PinRef(self.designator, self.pin)
        return None

    def to_dict(self) -> dict[str, Any]:
        payload: dict[str, Any] = {
            "x": round(self.x, 6),
            "y": round(self.y, 6),
            "side": self.side,
            "area_mm2": round(self.area_mm2, 6),
        }
        if self.designator:
            payload["designator"] = self.designator
        if self.pin:
            payload["pin"] = self.pin
        if self.net:
            payload["net"] = self.net
        return payload


@dataclass
class PhysicalComponent:
    """A component and the pads attributed to it."""

    designator: str
    placement: PlacementEntry | None = None
    pads: list[PhysicalPad] = field(default_factory=list)
    pin_count: int = 0
    origin: str = "geometry"

    def to_dict(self) -> dict[str, Any]:
        payload: dict[str, Any] = {
            "designator": self.designator,
            "pin_count": self.pin_count,
            "origin": self.origin,
            "pads": [pad.to_dict() for pad in self.pads],
        }
        if self.placement is not None:
            payload.update(
                {
                    "x": round(self.placement.mid_x, 6),
                    "y": round(self.placement.mid_y, 6),
                    "side": self.placement.side,
                    "footprint": self.placement.footprint,
                }
            )
        return payload


@dataclass
class PhysicalNetlist:
    """The reconstructed physical view of a board."""

    components: list[PhysicalComponent] = field(default_factory=list)
    pads: list[PhysicalPad] = field(default_factory=list)
    nets: list[CopperNet] = field(default_factory=list)
    warnings: list[str] = field(default_factory=list)
    metadata: dict[str, Any] = field(default_factory=dict)
    origin: str = "geometry"

    def component_infos(self) -> dict[str, ComponentInfo]:
        infos: dict[str, ComponentInfo] = {}
        for component in self.components:
            pins = {pad.pin: pad.pin or "" for pad in component.pads if pad.pin}
            placement = component.placement
            infos[component.designator] = ComponentInfo(
                designator=component.designator,
                name=(placement.device if placement and placement.device else component.designator),
                value=placement.value if placement else None,
                footprint=placement.footprint if placement else None,
                pins=pins,
            )
        return infos

    def to_netlist_graph(self) -> NetlistGraph:
        """Canonical graph over ``(designator, pin)`` pad identities.

        Every attributed pad contributes its pin-to-net binding.  Two pads of the *same*
        component can legitimately share a net (a trimmer's wiper strapped to one end, a
        shield tied to ground), and that self-connection is a genuine truth pair, so it is
        kept rather than filtered.
        """
        pin_to_net: dict[PinRef, str] = {}
        for pad in self.pads:
            ref = pad.ref
            if ref is not None and pad.net:
                pin_to_net[ref] = pad.net
        return NetlistGraph.build(self.component_infos(), pin_to_net, metadata=dict(self.metadata))

    def multi_pad_nets(self, minimum: int = MIN_NET_PADS) -> list[CopperNet]:
        return [net for net in self.nets if net.pad_count >= minimum]

    def net_pin_counts(self) -> dict[str, int]:
        counts: Counter[str] = Counter()
        for pad in self.pads:
            if pad.net:
                counts[pad.net] += 1
        return dict(counts)

    def unattributed_pads(self) -> list[PhysicalPad]:
        return [pad for pad in self.pads if not pad.designator]

    def summary(self) -> str:
        assigned = sum(1 for pad in self.pads if pad.designator)
        counts = self.net_pin_counts()
        multi = sum(1 for count in counts.values() if count >= MIN_NET_PADS)
        return (
            f"{len(self.components)} components, {len(self.pads)} pads ({assigned} attributed), "
            f"{len(counts)} nets ({multi} with >= {MIN_NET_PADS} pads), origin={self.origin}"
        )

    def to_dict(self) -> dict[str, Any]:
        return {
            "origin": self.origin,
            "components": [component.to_dict() for component in self.components],
            "pad_count": len(self.pads),
            "nets": self.net_pin_counts(),
            "copper_nets": [net.to_dict() for net in self.nets],
            "warnings": list(self.warnings),
            "metadata": dict(self.metadata),
        }


@dataclass
class GeometryNetlistResult:
    """Result of the purely geometric reconstruction path."""

    netlist: PhysicalNetlist
    alignment: AlignmentResult
    layers: dict[str, Any] = field(default_factory=dict)

    def to_dict(self) -> dict[str, Any]:
        return {
            "alignment": self.alignment.to_dict(),
            "netlist": self.netlist.to_dict(),
            "layers": {
                name: {
                    "flashes": len(layer.flashes),
                    "strokes": len(layer.strokes),
                    "regions": len(layer.regions),
                }
                for name, layer in self.layers.items()
                if layer is not None
            },
        }


@dataclass
class ReconstructionResult:
    """Everything the CLI and viewer need, from the geometric path and its evidence."""

    package: ManufacturingPackage
    netlist: PhysicalNetlist
    alignment: AlignmentResult
    geometry: PhysicalNetlist | None = None
    cross_check: NetlistDiffReport | None = None
    probe_netlist: PhysicalNetlist | None = None
    probe_alignment: AlignmentResult | None = None
    outline: Any = None
    derived: dict[str, Any] = field(default_factory=dict)
    warnings: list[str] = field(default_factory=list)

    def to_dict(self) -> dict[str, Any]:
        return {
            "alignment": self.alignment.to_dict(),
            "netlist": self.netlist.to_dict(),
            "geometry_netlist": self.geometry.to_dict() if self.geometry else None,
            "probe_netlist": self.probe_netlist.to_dict() if self.probe_netlist else None,
            "cross_check": self.cross_check.to_dict() if self.cross_check else None,
            "warnings": list(self.warnings),
            "package": {
                "root": str(self.package.root).replace("\\", "/"),
                "bom_count": len(self.package.bom),
                "placement_count": len(self.package.placements),
            },
            "derived": dict(self.derived),
        }


# ---------------------------------------------------------------------------
# Test-point netlist (authoritative where present)
# ---------------------------------------------------------------------------


def parse_test_point_netlist(text: str) -> dict[str, Any] | None:
    """Parse a ``FlyingProbeTesting.json`` payload into normalised structures.

    The file has ``components`` and ``pins`` sections, each a ``{fields, rows}`` table.
    Coordinates are in the file's ``lengthUnit`` (mil for JLCEDA) and are converted to mm
    here; net names are used verbatim because they come from the design's own netlist.
    Returns ``None`` when the payload is not a test-point file.
    """
    try:
        data = json.loads(text)
    except (json.JSONDecodeError, TypeError):
        return None
    if not isinstance(data, dict) or "pins" not in data:
        return None
    pins_section = data.get("pins")
    if not isinstance(pins_section, dict) or "fields" not in pins_section:
        return None
    scale = _MIL_TO_MM if str(data.get("lengthUnit", "")).lower() == "mil" else 1.0

    fields = [str(name) for name in pins_section["fields"]]
    index = {name: position for position, name in enumerate(fields)}
    required = {"PIN_NAME", "NET_NAME", "PIN_X", "PIN_Y"}
    if not required <= set(index):
        return None

    pins: list[dict[str, Any]] = []
    for row in pins_section["rows"]:
        name = str(row[index["PIN_NAME"]])
        designator, _, pin = name.partition("_")
        if not designator or not pin:
            continue
        pins.append(
            {
                "designator": designator,
                "pin": pin,
                "name": name,
                "net": str(row[index["NET_NAME"]]),
                "x": float(row[index["PIN_X"]]) * scale,
                "y": float(row[index["PIN_Y"]]) * scale,
                "layer": str(row[index.get("LAYER", -1)]) if "LAYER" in index else "",
                "pad_shape": str(row[index["PAD_SHAPE"]]) if "PAD_SHAPE" in index else "",
                "pad_size_x": float(row[index["PAD_SIZEX"]]) * scale if "PAD_SIZEX" in index else 0.0,
                "pad_size_y": float(row[index["PAD_SIZEY"]]) * scale if "PAD_SIZEY" in index else 0.0,
            }
        )

    components: list[dict[str, Any]] = []
    components_section = data.get("components")
    if isinstance(components_section, dict) and "fields" in components_section:
        comp_fields = [str(name) for name in components_section["fields"]]
        comp_index = {name: position for position, name in enumerate(comp_fields)}
        for row in components_section["rows"]:
            if "COMPONENT_NAME" not in comp_index:
                continue
            components.append(
                {
                    "designator": str(row[comp_index["COMPONENT_NAME"]]),
                    "layer": str(row[comp_index["LAYER"]]) if "LAYER" in comp_index else "",
                    "angle": float(row[comp_index["ANGLE"]]) if "ANGLE" in comp_index else 0.0,
                    "x": float(row[comp_index["X_COORDINATE"]]) * scale
                    if "X_COORDINATE" in comp_index
                    else 0.0,
                    "y": float(row[comp_index["Y_COORDINATE"]]) * scale
                    if "Y_COORDINATE" in comp_index
                    else 0.0,
                }
            )

    return {
        "unit": str(data.get("lengthUnit", "")),
        "scale": scale,
        "pins": pins,
        "components": components,
    }


def align_probe_to_gerber(
    probe: Mapping[str, Any],
    top_layer: GerberLayer,
    bottom_layer: GerberLayer | None,
    *,
    tolerance_mm: float = 0.5,
) -> AlignmentResult:
    """Recover the translation that puts test-point pad coordinates on the Gerber pads.

    The probe and the Gerber commonly disagree on the origin: this project's probe is centred
    on the board while its Gerber starts at the board corner, so tens of millimetres separate
    them.  Both files describe the *same pad positions*, so the offset is a classic point-set
    registration problem and is solved directly on the pad clouds rather than through the
    component abstraction — placements carry a footprint radius that is meaningless for
    matching raw probe points.

    The vote uses vector differences between probe pads and their nearest Gerber pads: the
    true translation recurs once per correctly paired pad, so the mode of the vector histogram
    is the answer, with the centroid difference as a fallback and a nearest-pad score deciding
    between them.
    """
    probe_points = [
        (float(entry["x"]), float(entry["y"])) for entry in probe.get("pins", [])
    ]
    gerber_points = [(pad.x, pad.y) for pad in _pads_of(top_layer, bottom_layer)]
    if not probe_points or not gerber_points:
        return AlignmentResult(transform=AlignTransform(), total=len(probe_points))

    gerber_tree = STRtree([Point(x, y) for x, y in gerber_points])

    # Vector vote: for each probe pad, the offsets to its few nearest Gerber pads.
    votes: dict[tuple[int, int], list[tuple[float, float]]] = {}
    grid = 0.25
    for x, y in probe_points:
        probe = Point(x, y).buffer(60.0)
        indexes = [int(match) for match in gerber_tree.query(probe)]
        if not indexes:
            continue
        ranked = sorted(
            indexes,
            key=lambda index: math.dist((x, y), gerber_points[index]),
        )[:4]
        for index in ranked:
            dx = gerber_points[index][0] - x
            dy = gerber_points[index][1] - y
            votes.setdefault((round(dx / grid), round(dy / grid)), []).append((dx, dy))

    hypotheses: list[tuple[float, float]] = []
    if votes:
        members = max(votes.values(), key=len)
        hypotheses.append(
            (
                sum(vector[0] for vector in members) / len(members),
                sum(vector[1] for vector in members) / len(members),
            )
        )
    # Centroid difference, which is exact when the two clouds cover the same area.
    hypotheses.append(
        (
            sum(point[0] for point in gerber_points) / len(gerber_points)
            - sum(point[0] for point in probe_points) / len(probe_points),
            sum(point[1] for point in gerber_points) / len(gerber_points)
            - sum(point[1] for point in probe_points) / len(probe_points),
        )
    )

    def score(dx: float, dy: float) -> tuple[int, float]:
        matched = 0
        total_distance = 0.0
        for x, y in probe_points:
            moved = Point(x + dx, y + dy)
            indexes = [int(match) for match in gerber_tree.query(moved.buffer(tolerance_mm))]
            if not indexes:
                continue
            nearest = min(
                math.dist((moved.x, moved.y), gerber_points[index]) for index in indexes
            )
            total_distance += nearest
            matched += 1
        return (matched, -total_distance)

    best = max(hypotheses, key=lambda hypothesis: score(*hypothesis))
    matched, negative_distance = score(*best)
    mean_distance = -negative_distance / matched if matched else 0.0

    return AlignmentResult(
        transform=AlignTransform(dx=best[0], dy=best[1]),
        matched=matched,
        total=len(probe_points),
        mean_distance_mm=mean_distance,
        tolerance_mm=tolerance_mm,
        warnings=[] if matched else ["probe pads could not be aligned to the Gerber pads"],
    )


def build_netlist_from_test_points(
    probe: Mapping[str, Any],
    placements: Sequence[PlacementEntry],
    *,
    alignment: AlignmentResult | None = None,
) -> PhysicalNetlist:
    """Build a :class:`PhysicalNetlist` from parsed test-point data.

    The probe file lists a through-hole pad once per copper layer, so rows are collapsed by
    ``(designator, pin)``.  Net names are kept exactly as the fab reports them; pads the probe
    calls ``NET_n`` are unnamed nets, which are genuine single-pin or unnamed connections and
    are preserved rather than invented.

    ``alignment`` translates the probe's own coordinate frame into the Gerber frame.  The
    probe usually shares the CPL's frame (both come from the same design database), which is
    not necessarily the frame the Gerber uses — the 555 export is centred around the board
    origin while its Gerber starts at the board corner.  Applying the alignment recovered from
    the CPL keeps the pads on top of the copper in the viewer and makes the geometric
    cross-check meaningful.
    """
    warnings: list[str] = []
    placement_lookup = {placement.designator: placement for placement in placements}

    pads_by_ref: dict[tuple[str, str], PhysicalPad] = {}
    for entry in probe.get("pins", []):
        key = (entry["designator"], entry["pin"])
        existing = pads_by_ref.get(key)
        if existing is None:
            x = float(entry["x"])
            y = float(entry["y"])
            if alignment is not None:
                x, y = alignment.transform.apply(x, y)
            pads_by_ref[key] = PhysicalPad(
                x=x,
                y=y,
                side="T" if str(entry.get("layer", "T")).upper().startswith("T") else "B",
                designator=entry["designator"],
                pin=str(entry["pin"]),
                net=str(entry["net"]) or None,
                area_mm2=float(entry.get("pad_size_x", 0.0)) * float(entry.get("pad_size_y", 0.0)),
            )
            continue
        if existing.net != (str(entry["net"]) or None):
            warnings.append(
                f"{entry['designator']}.{entry['pin']}: probe lists conflicting nets "
                f"({existing.net!r} vs {entry['net']!r}); keeping the first"
            )

    grouped: dict[str, list[PhysicalPad]] = {}
    for pad in pads_by_ref.values():
        grouped.setdefault(pad.designator or "?", []).append(pad)

    components: list[PhysicalComponent] = []
    for designator in sorted(grouped):
        pads = grouped[designator]
        placement = placement_lookup.get(designator)
        components.append(
            PhysicalComponent(
                designator=designator,
                placement=placement,
                pads=sorted(pads, key=lambda pad: pad.pin or ""),
                pin_count=len(pads),
                origin="test-point",
            )
        )

    missing = set(placement_lookup) - set(grouped)
    if missing:
        warnings.append(f"test-point data has no pads for: {sorted(missing)}")

    nets: dict[str, list[PhysicalPad]] = {}
    for pad in pads_by_ref.values():
        if pad.net:
            nets.setdefault(pad.net, []).append(pad)

    return PhysicalNetlist(
        components=components,
        pads=list(pads_by_ref.values()),
        nets=[],
        warnings=warnings,
        metadata={
            "source": "test-point-netlist",
            "unit": probe.get("unit"),
            "net_count": len(nets),
        },
        origin="test-point",
    )


# ---------------------------------------------------------------------------
# Pin inference (geometry path only)
# ---------------------------------------------------------------------------


def infer_pin_numbers(pads: Sequence[PhysicalPad]) -> list[PhysicalPad]:
    """Assign pin numbers to a component's pads, returning new pad objects.

    Board geometry carries no pin identity, so a documented rule is required and the
    resulting netlist is only pin-accurate up to it.

    * **Two-pad parts** — the pad with the larger Y is pin 1, which matches how a horizontal
      passive is drawn at rotation 0; a part rotated 90 degrees is handled because the
      placement rotation was already applied during alignment.
    * **Multi-pad parts** — pads are sorted by angle around the component centre starting at
      +X and going counter-clockwise, pin 1 nearest the start.  This is the conventional
      counter-clockwise pin-1 ordering for ICs and connectors.
    """
    if not pads:
        return []
    ordered = list(pads)
    if len(ordered) <= 2:
        ordered.sort(key=lambda pad: (-pad.y, pad.x))
        return [
            PhysicalPad(
                x=pad.x, y=pad.y, side=pad.side, designator=pad.designator,
                pin=str(index + 1), net=pad.net, area_mm2=pad.area_mm2,
            )
            for index, pad in enumerate(ordered)
        ]

    centre_x = sum(pad.x for pad in ordered) / len(ordered)
    centre_y = sum(pad.y for pad in ordered) / len(ordered)
    ordered.sort(
        key=lambda pad: (
            math.atan2(pad.y - centre_y, pad.x - centre_x) % (2 * math.pi),
            math.dist((pad.x, pad.y), (centre_x, centre_y)),
        )
    )
    return [
        PhysicalPad(
            x=pad.x, y=pad.y, side=pad.side, designator=pad.designator,
            pin=str(index + 1), net=pad.net, area_mm2=pad.area_mm2,
        )
        for index, pad in enumerate(ordered)
    ]


# ---------------------------------------------------------------------------
# Geometry path
# ---------------------------------------------------------------------------


def _pads_of(top_layer: GerberLayer, bottom_layer: GerberLayer | None) -> list[PadTarget]:
    pads = [PadTarget(x=x, y=y, side="T") for _c, x, y, _g in top_layer.flashes]
    if bottom_layer is not None:
        pads.extend(PadTarget(x=x, y=y, side="B") for _c, x, y, _g in bottom_layer.flashes)
    return pads


def _transform_placements(
    placements: Sequence[PlacementEntry], alignment: AlignmentResult
) -> list[PlacementEntry]:
    out: list[PlacementEntry] = []
    for placement in placements:
        x, y = alignment.transform.apply(placement.mid_x, placement.mid_y)
        out.append(
            PlacementEntry(
                designator=placement.designator,
                mid_x=x,
                mid_y=y,
                rotation_deg=placement.rotation_deg,
                side=placement.side,
                footprint=placement.footprint,
                device=placement.device,
                comment=placement.comment,
                value=placement.value,
                pins=placement.pins,
                ref_x=placement.ref_x,
                ref_y=placement.ref_y,
                pad_x=placement.pad_x,
                pad_y=placement.pad_y,
                smd=placement.smd,
                props=dict(placement.props),
            )
        )
    return out


def _pads_with_nets(
    layer: GerberLayer, side: str, nets: Sequence[CopperNet]
) -> list[PhysicalPad]:
    """Every flashed pad on ``layer``, tagged with the copper net it belongs to.

    Pads come from the layer's own flashes and are then looked up in the connectivity result.
    Iterating nets instead would emit a pad once per net it appears in.  Through-hole pads
    exist on both layers and are collapsed by :func:`_dedupe_through_hole_pads`.
    """
    net_of_geometry = [
        (net, feature.geometry)
        for net in nets
        for feature in net.features
        if feature.source == "flash"
    ]
    tree = STRtree([geometry for _net, geometry in net_of_geometry])

    pads: list[PhysicalPad] = []
    for _code, x, y, geometry in layer.flashes:
        if geometry.is_empty:
            continue
        net_name: str | None = None
        for match in tree.query(Point(x, y).buffer(1e-6)):
            try:
                index = int(match)
            except (TypeError, ValueError):
                continue
            candidate_net, candidate_geometry = net_of_geometry[index]
            if candidate_geometry.intersects(geometry):
                net_name = f"NET_{candidate_net.id}"
                break
        pads.append(
            PhysicalPad(x=x, y=y, side=side, net=net_name, area_mm2=geometry.area)
        )
    return pads


def _dedupe_through_hole_pads(
    top_pads: Sequence[PhysicalPad], bottom_pads: Sequence[PhysicalPad]
) -> tuple[list[PhysicalPad], list[PhysicalPad]]:
    """Collapse through-hole pads present on both copper layers into one pad."""
    top_positions = {(round(pad.x, 3), round(pad.y, 3)) for pad in top_pads}
    remaining = [
        pad for pad in bottom_pads if (round(pad.x, 3), round(pad.y, 3)) not in top_positions
    ]
    return list(top_pads), remaining


def _nearest_placement(pad: PhysicalPad, placements: Sequence[PlacementEntry]) -> str | None:
    """Designator of the component whose CPL centre is nearest ``pad``.

    This is the ownership tie-breaker used when a large package's search horizon overlaps a
    small neighbour's pads: the pad belongs to whichever centre is closest, which is the same
    Voronoi partition the editor itself would draw.
    """
    best: tuple[float, str] | None = None
    for placement in placements:
        distance = math.dist((pad.x, pad.y), (placement.mid_x, placement.mid_y))
        if best is None or distance < best[0]:
            best = (distance, placement.designator)
    return best[1] if best is not None else None


def _attribute_pads(
    pads: Sequence[PhysicalPad],
    placements: Sequence[PlacementEntry],
    *,
    anchor_tolerance_mm: float = 0.05,
    symmetry_tolerance_mm: float = 1.0,
) -> tuple[list[PhysicalComponent], list[PhysicalPad], list[str]]:
    """Attach each pad to exactly one component and give every attributed pad its pin.

    A pure nearest-centre match is not good enough on a real board.  Footprint radii
    overlap badly (a 0402 capacitor's pads sit 0.4 mm from its centre while a P10.5 lead
    resistor's sit 5.25 mm from its own), so ranking a pad by raw distance to a component
    centre lets a big part steal a small part's pad.  Two stronger facts are used first:

    1. **Pin-1 anchor.**  The CPL's ``Pad X``/``Pad Y`` columns are the coordinates of the
       component's *first pad* (JLCEDA writes exactly that; measured residual on a real
       board is < 1 um).  Where that anchor is present it pins pad 1 to the correct
       component outright, which resolves the overlap with certainty instead of by score.
    2. **Package symmetry.**  Pin 2 of a 2-pin part is the reflection of pin 1 through the
       CPL's ``Mid X``/``Mid Y`` centre; for a multi-pin part the remaining pads are ordered
       counter-clockwise from pin 1, which is the conventional pin numbering for DIP/SOIC.
       This turns one anchored pad into the whole pin set.

    Only components the anchors did not resolve fall back to nearest-centre assignment,
    and a pad that no anchor reaches stays unattributed rather than being forced onto a
    neighbour — an unattributed pad is a visible, honest gap, whereas a wrong attribution
    silently rewrites the netlist.
    """
    warnings: list[str] = []
    pad_list = [PhysicalPad(x=p.x, y=p.y, side=p.side, net=p.net, area_mm2=p.area_mm2) for p in pads]
    points = [pad.point for pad in pad_list]
    tree = STRtree(points) if points else None

    owner: dict[int, str] = {}
    pin_of: dict[tuple[str, str], int] = {}
    available = set(range(len(pad_list)))

    def claim(index: int, designator: str, pin: str) -> None:
        owner[index] = designator
        pin_of[(designator, pin)] = index
        available.discard(index)

    def free(indexes: Iterable[int]) -> list[int]:
        return [index for index in indexes if index in available]

    # 1) Pin 1 from the CPL's own pin-1 anchor.
    unresolved: list[PlacementEntry] = []
    for placement in placements:
        if tree is None or placement.pad_x is None or placement.pad_y is None:
            unresolved.append(placement)
            continue
        anchor = Point(placement.pad_x, placement.pad_y)
        indexes = free(int(match) for match in tree.query(anchor.buffer(anchor_tolerance_mm)))
        if not indexes:
            unresolved.append(placement)
            continue
        best = min(indexes, key=lambda i: math.dist((anchor.x, anchor.y), (pad_list[i].x, pad_list[i].y)))
        if math.dist((anchor.x, anchor.y), (pad_list[best].x, pad_list[best].y)) > anchor_tolerance_mm:
            unresolved.append(placement)
            continue
        claim(best, placement.designator, "1")

    # 2) The rest of each anchored component's pins, from its own package symmetry.
    #
    # Two-pin parts are exact: pin 2 is pin 1 reflected through the CPL centre, which is how
    # a symmetric passive is drawn.  For a 3+ pin part the remaining pins are the free pads
    # inside the footprint radius, taken counter-clockwise from pin 1 — the conventional
    # DIP/SOIC numbering.  The radius gate matters: without it a large package's search
    # horizon overlaps its neighbours and it sweeps up their pads, which corrupts several
    # nets at once.  When the footprint name gives no usable dimension the radius is small
    # and the component keeps only its anchored pin, which is an honest, visible partial
    # result rather than a silently wrong netlist.
    for placement in placements:
        first = pin_of.get((placement.designator, "1"))
        if first is None or tree is None:
            continue
        expected = max(int(placement.pins), 1)
        if expected == 1:
            continue
        pin1 = (pad_list[first].x, pad_list[first].y)
        if expected == 2:
            mirrored = (2 * placement.mid_x - pin1[0], 2 * placement.mid_y - pin1[1])
            indexes = free(
                int(match) for match in tree.query(Point(*mirrored).buffer(symmetry_tolerance_mm))
            )
            if not indexes:
                continue
            best = min(indexes, key=lambda i: math.dist(mirrored, (pad_list[i].x, pad_list[i].y)))
            if math.dist(mirrored, (pad_list[best].x, pad_list[best].y)) <= symmetry_tolerance_mm:
                claim(best, placement.designator, "2")
            continue
        radius = footprint_radius_mm(placement.pins, footprint=placement.footprint)
        indexes = free(
            int(match)
            for match in tree.query(Point(placement.mid_x, placement.mid_y).buffer(radius))
        )
        start = math.atan2(pin1[1] - placement.mid_y, pin1[0] - placement.mid_x)
        ranked = sorted(
            indexes,
            key=lambda i: (
                math.atan2(pad_list[i].y - placement.mid_y, pad_list[i].x - placement.mid_x) - start
            )
            % (2 * math.pi),
        )
        for order, index in enumerate(ranked[: expected - 1], start=2):
            claim(index, placement.designator, str(order))

    # 3) Fallback: nearest component centre, honouring each component's pin capacity.
    if available:
        candidates: list[tuple[float, int, str]] = []
        for index in available:
            for placement in placements:
                candidates.append(
                    (
                        math.dist((pad_list[index].x, pad_list[index].y), (placement.mid_x, placement.mid_y)),
                        index,
                        placement.designator,
                    )
                )
        candidates.sort()
        counts: Counter[str] = Counter(designator for designator, _pin in pin_of)
        capacity = {
            placement.designator: max(int(placement.pins), 1) for placement in placements
        }
        for _distance, index, designator in candidates:
            if index not in available:
                continue
            if counts[designator] >= capacity[designator]:
                continue
            pin = str(counts[designator] + 1)
            while (designator, pin) in pin_of:  # a gap left by symmetry, e.g. 2 pins of 3
                counts[designator] += 1
                pin = str(counts[designator] + 1)
            claim(index, designator, pin)
            counts[designator] += 1

    # Assemble components from the resulting ownership map.
    components = {
        placement.designator: PhysicalComponent(
            designator=placement.designator,
            placement=placement,
            pin_count=max(int(placement.pins), 1),
            origin="geometry",
        )
        for placement in placements
    }
    attributed: list[PhysicalPad] = []
    for (designator, pin), index in sorted(pin_of.items(), key=lambda kv: (kv[0][0], kv[0][1])):
        pad = pad_list[index]
        numbered = PhysicalPad(
            x=pad.x,
            y=pad.y,
            side=pad.side,
            designator=designator,
            pin=pin,
            net=pad.net,
            area_mm2=pad.area_mm2,
        )
        components[designator].pads.append(numbered)
        attributed.append(numbered)

    for component in components.values():
        component.pads.sort(key=lambda pad: pad.pin or "")
        expected = component.pin_count
        found = len(component.pads)
        if found == 0:
            warnings.append(f"{component.designator}: no pad found in copper")
        elif found < expected:
            warnings.append(
                f"{component.designator}: only {found} of {expected} pins found in copper"
            )

    stray = [index for index in range(len(pad_list)) if index not in owner]
    if stray:
        warnings.append(f"{len(stray)} pad(s) belong to no component")
        attributed.extend(
            PhysicalPad(x=pad_list[index].x, y=pad_list[index].y, side=pad_list[index].side,
                        net=pad_list[index].net, area_mm2=pad_list[index].area_mm2)
            for index in stray
        )
    return list(components.values()), attributed, warnings


def build_physical_netlist(
    top_layer: GerberLayer,
    bottom_layer: GerberLayer | None,
    drills: DrillFile | Sequence[Any],
    placements: Sequence[PlacementEntry],
    *,
    alignment: AlignmentResult | None = None,
    inner_layers: Mapping[str, GerberLayer] | None = None,
) -> PhysicalNetlist:
    """Fuse copper connectivity with placements into a geometric :class:`PhysicalNetlist`."""
    alignment = alignment or align_placements(placements, _pads_of(top_layer, bottom_layer))
    transformed = _transform_placements(placements, alignment)
    nets = extract_copper_nets(
        top_layer, bottom_layer, drills, inner_layers=inner_layers, plated_only=True
    )

    top_pads = _pads_with_nets(top_layer, "T", nets)
    bottom_pads = (
        _pads_with_nets(bottom_layer, "B", nets) if bottom_layer is not None else []
    )
    top_pads, bottom_pads = _dedupe_through_hole_pads(top_pads, bottom_pads)

    components, attributed, warnings = _attribute_pads(top_pads + bottom_pads, transformed)
    stray = sum(1 for pad in attributed if not pad.designator)
    return PhysicalNetlist(
        components=components,
        pads=attributed,
        nets=nets,
        warnings=warnings,
        metadata={
            "source": "geometric-reconstruction",
            "alignment": alignment.to_dict(),
            "top_pads": len(top_pads),
            "bottom_pads": len(bottom_pads),
            "attributed_pads": len(attributed) - stray,
            "unattributed_pads": stray,
            "pin_rule": "cpl-pin1-anchor+package-symmetry",
        },
        origin="geometry",
    )


# ---------------------------------------------------------------------------
# Layer conditioning
# ---------------------------------------------------------------------------


def clip_layer_to_outline(layer: GerberLayer, outline: Any) -> GerberLayer:
    """Return a copy of ``layer`` with geometry trimmed to the board outline.

    Bounds alone do not make a layer trustworthy: a stray trace spanning the whole board
    still lies inside the outline.  :func:`keep_pad_connected_copper` removes those.
    """
    from shapely.geometry import MultiPolygon

    if isinstance(outline, MultiPolygon):
        outline = max(outline.geoms, key=lambda part: part.area)
    padded = outline.buffer(1e-6)

    clipped = GerberLayer(
        path=layer.path,
        unit=layer.unit,
        format=layer.format,
        apertures=dict(layer.apertures),
        macros=dict(layer.macros),
        warnings=list(layer.warnings),
    )
    dropped = 0
    for code, x, y, geometry in layer.flashes:
        if not padded.contains(geometry.centroid):
            dropped += 1
            continue
        clipped.flashes.append((code, x, y, geometry))
        clipped.geometry.append(geometry)
    for code, width, line in layer.strokes:
        trimmed = line.intersection(padded)
        if trimmed.is_empty:
            dropped += 1
            continue
        pieces = list(trimmed.geoms) if hasattr(trimmed, "geoms") else [trimmed]
        for piece in pieces:
            if piece.geom_type != "LineString" or piece.length <= 0:
                continue
            clipped.strokes.append((code, width, piece))
            clipped.geometry.append(
                piece.buffer(
                    max(width, 0.0) / 2.0, cap_style="round", join_style="round", quad_segs=4
                )
            )
    for polygon in layer.regions:
        trimmed = polygon.intersection(padded)
        if trimmed.is_empty:
            dropped += 1
            continue
        for piece in list(trimmed.geoms) if hasattr(trimmed, "geoms") else [trimmed]:
            if piece.geom_type != "Polygon" or piece.is_empty:
                continue
            clipped.regions.append(piece)
            clipped.geometry.append(piece)
    if dropped:
        clipped.warnings.append(f"{dropped} copper item(s) outside the board outline dropped")
    return clipped


def keep_pad_connected_copper(
    layer: GerberLayer,
    *,
    radius_mm: float = 0.6,
    max_gap_mm: float = 0.05,
) -> GerberLayer:
    """Keep only copper that reaches a pad, dropping floating stray geometry.

    Every trace on a real board exists to connect pads or a pad to a pour; copper touching no
    pad is stray geometry from another design sharing the document.  This project's ``.GTL``
    is exactly that case, and leaving the strays in welds the whole netlist into one island.

    A stroke is kept when an endpoint is within ``radius_mm`` of a pad, or when an endpoint is
    within ``max_gap_mm`` of an already-kept stroke's endpoint (so segment chains survive).
    The set is grown to a fixed point so a chain hanging off a pad is retained whole.
    """
    if not layer.flashes:
        return layer
    pad_points = [Point(x, y) for _code, x, y, _geometry in layer.flashes]
    pad_tree = STRtree(pad_points)

    kept_lines: list[tuple[int, float, Any]] = []
    kept_endpoints: list[Point] = []
    remaining = list(layer.strokes)

    # Seed: strokes whose endpoint reaches a pad.
    for code, width, line in remaining:
        coords = list(line.coords)
        if not coords:
            continue
        if any(len(pad_tree.query(Point(point).buffer(radius_mm))) > 0 for point in (coords[0], coords[-1])):
            kept_lines.append((code, width, line))
            kept_endpoints.extend([Point(coords[0]), Point(coords[-1])])
    seeded = {id(line) for _code, _width, line in kept_lines}
    remaining = [item for item in remaining if id(item[2]) not in seeded]

    # Grow along endpoint adjacency until nothing more joins.
    while remaining:
        tree = STRtree(kept_endpoints) if kept_endpoints else None
        if tree is None:
            break
        added: list[tuple[int, float, Any]] = []
        still: list[tuple[int, float, Any]] = []
        for item in remaining:
            code, width, line = item
            coords = list(line.coords)
            ends = [Point(coords[0]), Point(coords[-1])] if coords else []
            if ends and any(len(tree.query(end.buffer(max_gap_mm))) > 0 for end in ends):
                added.append(item)
            else:
                still.append(item)
        if not added:
            break
        for code, width, line in added:
            coords = list(line.coords)
            kept_lines.append((code, width, line))
            kept_endpoints.extend([Point(coords[0]), Point(coords[-1])])
        remaining = still

    kept = GerberLayer(
        path=layer.path,
        unit=layer.unit,
        format=layer.format,
        apertures=dict(layer.apertures),
        macros=dict(layer.macros),
        warnings=list(layer.warnings),
        flashes=list(layer.flashes),
        geometry=[geometry for _code, _x, _y, geometry in layer.flashes],
    )
    for code, width, line in kept_lines:
        kept.strokes.append((code, width, line))
        kept.geometry.append(
            line.buffer(
                max(width, 0.0) / 2.0, cap_style="round", join_style="round", quad_segs=4
            )
        )

    dropped = len(layer.strokes) - len(kept_lines)
    stroke_tree = STRtree([line for _code, _width, line in kept_lines]) if kept_lines else None
    for polygon in layer.regions:
        reaches_pad = len(pad_tree.query(polygon)) > 0
        reaches_stroke = stroke_tree is not None and len(stroke_tree.query(polygon)) > 0
        if reaches_pad or reaches_stroke:
            kept.regions.append(polygon)
            kept.geometry.append(polygon)
        else:
            dropped += 1
    if dropped:
        kept.warnings.append(f"{dropped} floating copper item(s) dropped (no pad contact)")
    return kept


# ---------------------------------------------------------------------------
# End-to-end
# ---------------------------------------------------------------------------


def _layer_from_package(path: Path | None) -> GerberLayer | None:
    return parse_gerber_file(path) if path is not None else None


def reconstruct_from_package(
    package: ManufacturingPackage,
    *,
    tolerance_mm: float = 0.5,
    clip: bool = True,
    build_geometry: bool = True,
    probe_mode: str = "cross_check",
) -> ReconstructionResult:
    """Reconstruct the physical netlist of a production package from its copper geometry.

    The reported netlist always comes from **copper connectivity** joined with the CPL's
    pad anchors.  That path has no dependency on any proprietary side file, so the same
    code answers for exports from any EDA tool.

    ``probe_mode`` controls the optional JLCEDA ``FlyingProbeTesting.json``:

    * ``"cross_check"`` (default) — parse it if the package carries one and report the
      connectivity F1 between it and the geometric netlist.  A low score is a genuine
      finding (the package's own copper and its own fab test data disagree), and it is
      reported as a warning rather than swallowed;
    * ``"ignore"`` — never look at it.  This is the honest setting for measuring the
      geometric path, and it is what the acceptance evidence for a real board uses;
    * ``"off"`` / ``False``-like values are treated as ``"ignore"``.

    ``build_geometry=False`` skips the geometric netlist entirely and returns only the
    probe netlist when one exists; it is a debugging aid, not the product path.
    """
    from .ingest import LayerRole

    top_path, bottom_path, outline_path = package.pick_geometry_package()
    if top_path is None:
        raise ValueError(f"package {package.root} has no top copper layer")
    top_layer = parse_gerber_file(top_path)
    bottom_layer = _layer_from_package(bottom_path)

    warnings: list[str] = []
    outline = None
    if clip and outline_path is not None:
        outline_layer = parse_gerber_file(outline_path)
        outline = outline_layer.centerline_outline() or outline_layer.outline_polygon()
        if outline is not None and not outline.is_empty:
            top_layer = clip_layer_to_outline(top_layer, outline)
            if bottom_layer is not None:
                bottom_layer = clip_layer_to_outline(bottom_layer, outline)
            warnings.append(
                f"copper clipped to the {outline.bounds[2] - outline.bounds[0]:.2f} x "
                f"{outline.bounds[3] - outline.bounds[1]:.2f} mm board outline"
            )
        else:
            warnings.append("board outline could not be traced; copper not clipped")

    target_pads = _pads_of(top_layer, bottom_layer)
    alignment = align_placements(package.placements, target_pads, tolerance_mm=tolerance_mm)

    drill_files = package.drill_files()
    plated = next((item for item in drill_files if item.role is LayerRole.DRILL_PLATED), None)
    drills = parse_excellon_file(plated.path) if plated is not None else DrillFile(plated=True, hits=[])
    if plated is None:
        warnings.append("no plated drill file: through-hole pads cannot bridge the two layers")

    probe = None
    if str(probe_mode).lower() != "ignore":
        probe = load_test_point_data(package)

    geometry: PhysicalNetlist | None = None
    netlist: PhysicalNetlist
    cross_check: NetlistDiffReport | None = None
    probe_netlist: PhysicalNetlist | None = None
    probe_alignment: AlignmentResult | None = None

    if build_geometry:
        connected_top = keep_pad_connected_copper(top_layer) if clip else top_layer
        connected_bottom = (
            keep_pad_connected_copper(bottom_layer)
            if (clip and bottom_layer is not None)
            else bottom_layer
        )
        geometry = build_physical_netlist(
            connected_top,
            connected_bottom,
            drills,
            package.placements,
            alignment=alignment,
        )
        warnings.extend(geometry.warnings)
        netlist = geometry
    else:  # pragma: no cover - diagnostic path
        netlist = PhysicalNetlist(origin="empty")

    if probe is not None:
        probe_alignment = align_probe_to_gerber(probe, top_layer, bottom_layer)
        probe_netlist = build_netlist_from_test_points(
            probe, package.placements, alignment=probe_alignment
        )
        if not build_geometry:
            netlist = probe_netlist
        if geometry is not None:
            cross_check = compare_pin_net_pairs(
                geometry.to_netlist_graph(),
                probe_netlist.to_netlist_graph(),
                compare_components=False,
            )
            warnings.append(
                f"flying-probe cross-check of the geometric netlist (evidence only, the "
                f"reported netlist is geometry): F1={cross_check.f1:.4f} "
                f"(P={cross_check.precision:.4f}, R={cross_check.recall:.4f})"
            )
            if cross_check.f1 < 0.95:
                warnings.append(
                    "WARNING: this package's copper and its flying-probe data disagree "
                    f"(F1={cross_check.f1:.4f}); treat it as a damaged/inconsistent export"
                )

    if build_geometry:
        attributed = len([pad for pad in netlist.pads if pad.designator])
        warnings.append(
            f"geometric netlist: {attributed}/{len(netlist.pads)} pads attributed to a "
            f"component (pin rule: CPL pin-1 anchor + package symmetry)"
        )

    result = ReconstructionResult(
        package=package,
        netlist=netlist,
        alignment=alignment,
        geometry=geometry if geometry is not netlist else None,
        cross_check=cross_check,
        probe_netlist=probe_netlist,
        probe_alignment=probe_alignment,
        warnings=warnings,
    )
    result.outline = outline
    return result


def load_test_point_data(package: ManufacturingPackage) -> dict[str, Any] | None:
    """Find and parse the flying-probe file that belongs to the selected geometry package.

    Every Gerber archive in a JLCEDA export carries its **own** ``FlyingProbeTesting.json``,
    and the archives may describe different boards.  The probe must therefore be read from the
    same archive (or directory) as the copper layers that were selected, otherwise its
    coordinates describe a different board and every pad lands in the wrong place.

    Falls back to a package-wide search only when the selected geometry has no sibling probe,
    and reports that fallback in the returned payload so the caller can warn.
    """
    top_path, _bottom, _outline = package.pick_geometry_package()
    if top_path is None:
        return None
    geometry_dir = Path(top_path).parent
    archive_for_dir = _archive_for_directory(package, geometry_dir)

    if archive_for_dir is not None:
        parsed = _probe_from_archive(archive_for_dir)
        if parsed is not None:
            parsed["source"] = f"{archive_for_dir.name}:FlyingProbeTesting.json"
            return parsed

    for candidate in sorted(geometry_dir.glob("*.json")):
        if "probe" not in candidate.name.lower():
            continue
        try:
            parsed = parse_test_point_netlist(candidate.read_text(encoding="utf-8", errors="replace"))
        except OSError:
            continue
        if parsed is not None:
            parsed["source"] = str(candidate).replace("\\", "/")
            return parsed

    # Last resort: any probe file in the package, clearly flagged as possibly mismatched.
    for item in package.files:
        if item.path.suffix.lower() != ".json" or "probe" not in item.path.name.lower():
            continue
        try:
            parsed = parse_test_point_netlist(item.path.read_text(encoding="utf-8", errors="replace"))
        except OSError:
            continue
        if parsed is not None:
            parsed["source"] = str(item.path).replace("\\", "/")
            parsed["mismatched_geometry"] = True
            return parsed
    return None


def _archive_for_directory(
    package: ManufacturingPackage, directory: Path
) -> Path | None:
    """Return the archive whose extraction produced ``directory``, if any.

    Archives are unpacked into scratch directories now, so the mapping cannot be inferred
    from names; the package records it while walking (``archive_map``).  A directory that
    was already on disk (no archive behind it) returns ``None``.
    """
    directory = Path(directory).resolve()
    for extracted, archive in (package.archive_map or {}).items():
        if Path(extracted).resolve() == directory:
            return Path(archive)
    # A file may sit in a *sub*directory of an extraction; walk the ancestry.
    for extracted, archive in (package.archive_map or {}).items():
        extracted_path = Path(extracted).resolve()
        if directory.is_relative_to(extracted_path):
            return Path(archive)
    return None


def _probe_from_archive(archive: Path) -> dict[str, Any] | None:
    """Read the first flying-probe JSON from inside ``archive``."""
    try:
        with zipfile.ZipFile(archive) as zf:
            for name in zf.namelist():
                if name.lower().endswith(".json") and "probe" in name.lower():
                    parsed = parse_test_point_netlist(
                        zf.read(name).decode("utf-8", errors="replace")
                    )
                    if parsed is not None:
                        return parsed
    except (zipfile.BadZipFile, OSError, KeyError):
        return None
    return None


def score_against_schematic(
    physical: PhysicalNetlist,
    truth: NetlistGraph | str | Mapping[str, Any],
    *,
    compare_components: bool = False,
) -> NetlistDiffReport:
    """Score a reconstruction against the project's real netlist with connectivity F1."""
    if isinstance(truth, (str, Mapping)):
        truth_graph = parse_jlceda_netlist(truth)
    else:
        truth_graph = truth
    return compare_pin_net_pairs(
        physical.to_netlist_graph(), truth_graph, compare_components=compare_components
    )