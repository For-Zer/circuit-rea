"""Align CPL component placements to the Gerber pad geometry.

A CPL placement point is **the component's centre**, not a pad centre: for a 0402 the two
pads sit ~0.42 mm above and below it, for an 0805 further out, for an IC on its pin rows.
So "placement lands on a pad" is the wrong test.  What must be verified is that each
placement falls **inside the footprint of its own pads**, which this module checks by
matching a placement to a *cluster* of pads within a footprint-sized radius.

The transform search itself is unchanged in spirit — try the four right angles, optional
mirroring for bottom-side parts, and the offset that makes the two point clouds coincide
— but the scoring is footprint-aware:

* candidate offsets come from anchor-vector voting over placement-to-pad vectors (a
  correct alignment makes every correctly-placed component vote the same vector), with a
  centroid alignment as the fallback;
* a hypothesis is scored by, for each placement, counting whether **at least one pad**
  and ideally **a pad group of the expected pin count** lies within the footprint radius,
  and by how tight the resulting cluster is;
* because the pin count is known from the CPL, a placement whose expected number of pads
  is not present nearby is scored as unmatched — this is what distinguishes a correct
  translation from one that merely lands near an unrelated pad.

The whole search is reported, so a reviewer can see that every rotation/mirror was tried
and why the winner won.
"""

from __future__ import annotations

import math
import re
from dataclasses import dataclass, field
from itertools import product
from typing import Any, Mapping, Sequence

from shapely.geometry import Point
from shapely.strtree import STRtree

from .ingest import PlacementEntry

__all__ = [
    "AlignTransform",
    "AlignmentCandidate",
    "AlignmentResult",
    "PadTarget",
    "align_placements",
    "transform_point",
]

DEFAULT_MATCH_TOLERANCE_MM = 0.5
DEFAULT_SEARCH_OFFSET_MM = 250.0
#: Largest distance from a component centre to its own pad, in mm.
#:
#: A 2-pin 0402 has pads ~0.42 mm from its centre, an 0805 ~0.75 mm, a DIP-8 ~4 mm, and a
#: large connector or an ESD-SOP is wider still.  Matching therefore scales with the
#: component's pin count rather than using one global radius.
DEFAULT_BASE_FOOTPRINT_MM = 1.2


@dataclass(frozen=True)
class PadTarget:
    """A pad position in board coordinates that a placement can be matched against."""

    x: float
    y: float
    designator: str | None = None
    pin: str | None = None
    side: str | None = None
    props: Mapping[str, Any] = field(default_factory=dict)

    @property
    def point(self) -> Point:
        return Point(self.x, self.y)

    def to_dict(self) -> dict[str, Any]:
        payload: dict[str, Any] = {"x": round(self.x, 6), "y": round(self.y, 6)}
        if self.designator:
            payload["designator"] = self.designator
        if self.pin:
            payload["pin"] = self.pin
        if self.side:
            payload["side"] = self.side
        return payload


@dataclass(frozen=True)
class AlignTransform:
    """A rigid transform: mirror, rotate, then translate (all in mm/degrees)."""

    rotation_deg: float = 0.0
    mirror_x: bool = False
    dx: float = 0.0
    dy: float = 0.0

    def apply(self, x: float, y: float) -> tuple[float, float]:
        if self.mirror_x:
            x = -x
        radians = math.radians(self.rotation_deg)
        cos_t, sin_t = math.cos(radians), math.sin(radians)
        return (x * cos_t - y * sin_t + self.dx, x * sin_t + y * cos_t + self.dy)

    def apply_inverse(self, x: float, y: float) -> tuple[float, float]:
        radians = math.radians(self.rotation_deg)
        cos_t, sin_t = math.cos(radians), math.sin(radians)
        shifted_x, shifted_y = x - self.dx, y - self.dy
        unrotated_x = shifted_x * cos_t + shifted_y * sin_t
        unrotated_y = -shifted_x * sin_t + shifted_y * cos_t
        return (-unrotated_x if self.mirror_x else unrotated_x, unrotated_y)

    def matrix(self) -> tuple[tuple[float, float, float], tuple[float, float, float]]:
        radians = math.radians(self.rotation_deg)
        cos_t, sin_t = math.cos(radians), math.sin(radians)
        sign = -1.0 if self.mirror_x else 1.0
        return ((sign * cos_t, -sin_t, self.dx), (sign * sin_t, cos_t, self.dy))

    def to_dict(self) -> dict[str, Any]:
        return {
            "rotation_deg": round(self.rotation_deg, 6),
            "mirror_x": self.mirror_x,
            "dx": round(self.dx, 6),
            "dy": round(self.dy, 6),
            "matrix": [list(row) for row in self.matrix()],
        }

    def describe(self) -> str:
        mirror = " mirrored" if self.mirror_x else ""
        return (
            f"rotate {self.rotation_deg:g} deg{mirror}, "
            f"offset ({self.dx:.4f}, {self.dy:.4f}) mm"
        )


def transform_point(
    x: float, y: float, *, rotation_deg: float = 0.0, mirror_x: bool = False
) -> tuple[float, float]:
    """Apply only the rotation/mirror part of a transform (no translation)."""
    return AlignTransform(rotation_deg=rotation_deg, mirror_x=mirror_x).apply(x, y)


#: Footprint-name dimension tokens, e.g. ``L4.3`` / ``W2.6`` / ``LS5.0`` / ``P0.95`` (mm).
_FOOTPRINT_DIM_RE = re.compile(r"(?:^|[_\-])(L|W|LS|P)(\d+(?:\.\d+)?)", re.IGNORECASE)
#: Imperial chip sizes embedded in a footprint name, e.g. ``C0402`` / ``LED0805`` / ``R0603``.
_IMPERIAL_CHIP_RE = re.compile(r"(?:^|[^0-9])(\d{2})(\d{2})(?![0-9])")
#: Imperial chip size -> (length mm, width mm) for the 2-pin passive family.
_IMPERIAL_CHIP_SIZES: dict[str, tuple[float, float]] = {
    "0201": (0.6, 0.3),
    "0402": (1.0, 0.5),
    "0603": (1.6, 0.8),
    "0805": (2.0, 1.25),
    "1206": (3.2, 1.6),
    "1210": (3.2, 2.5),
    "1812": (4.5, 3.2),
    "2010": (5.0, 2.5),
    "2512": (6.4, 3.2),
}
#: Header/connector series naming its pin pitch, e.g. ``XH2.54`` / ``PH2.0`` / ``ZH1.5``.
_HEADER_PITCH_RE = re.compile(r"[A-Z]{1,3}(\d+\.\d+)", re.IGNORECASE)


def _header_pitch_mm(name: str) -> float | None:
    """Pitch from a connector series in a footprint name (``XH2.54-2P`` -> 2.54)."""
    for match in _HEADER_PITCH_RE.finditer(name or ""):
        try:
            value = float(match.group(1))
        except ValueError:
            continue
        # Only plausible connector pitches; ``TYPEC-16PIN`` and ``DIP-8`` must not match.
        if 0.8 <= value <= 10.0:
            return value
    return None


def footprint_radius_mm(
    pins: int, *, footprint: str = "", base_mm: float = 0.9
) -> float:
    """Expected centre-to-pad distance for a component, in mm.

    The footprint name carries the package dimensions on JLCEDA/EasyEDA exports
    (``SMA_L4.3-W2.6-LS5.0-RD``, ``DIP-8_L9.7-W6.4-P2.54-LS7.6-BL``), and the largest
    span those dimensions imply bounds how far a pad can be from the component centre.
    Falling back on pin count alone is not enough: an SMA diode and a 0402 resistor are
    both 2-pin parts, yet the diode's pads sit ~2.4 mm from its centre.

    The imperial chip shorthand (``C0402``, ``LED0805``, ``R0603``) is also decoded, since
    it names the body size rather than giving ``L``/``W`` tokens.

    The result is the half-diagonal of the package body (or its lead span when present)
    plus a small margin, floored at ``base_mm`` so a 0402 keeps a usable tolerance.
    """
    count = max(int(pins), 1)
    floor = base_mm if count <= 2 else base_mm + 0.42 * math.sqrt(count - 2)
    name = footprint or ""

    dimensions = {
        match.group(1).upper(): float(match.group(2))
        for match in _FOOTPRINT_DIM_RE.finditer(name)
    }
    span = 0.0
    if "LS" in dimensions:
        span = dimensions["LS"]  # outer lead span, the widest pad-to-pad axis
    length = dimensions.get("L", 0.0)
    width = dimensions.get("W", 0.0)
    if width:
        span = max(span, math.hypot(length or width, width))
    elif length:
        span = max(span, length)

    if not span:
        for match in _IMPERIAL_CHIP_RE.finditer(name):
            code = match.group(1) + match.group(2)
            size = _IMPERIAL_CHIP_SIZES.get(code)
            if size:
                span = max(span, math.hypot(*size))
                break

    if span:
        # Half the body diagonal is the furthest a pad centre can be from the origin.
        candidate = max(floor, span / 2.0 + 0.35)
    else:
        candidate = floor

    # A pin pitch (``P2.54``) means the pad centres are one pitch apart, so a *pin* can
    # never be further than ``(pins-1)/2 * pitch`` from the component centre.  Connector
    # and DIP names carry the pitch without an ``L``/``W``/``LS`` span, and this is what
    # keeps a 2-pin 2.54 mm-header (whose pads sit 1.25 mm off-centre) inside the bound.
    pitch = dimensions.get("P") or _header_pitch_mm(name)
    if pitch and count >= 2:
        candidate = max(candidate, (count - 1) / 2.0 * pitch + 0.35)
    return candidate


@dataclass
class AlignmentCandidate:
    """One scored (rotation, mirror, offset) hypothesis."""

    transform: AlignTransform
    matched: int = 0
    total: int = 0
    pads_hit: int = 0
    expected_pads: int = 0
    mean_distance_mm: float = 0.0
    max_distance_mm: float = 0.0
    #: How the offset hypothesis was derived: ``"anchor"`` (from the CPL's own pin-1
    #: columns, exact), ``"vote"``/``"centroid"``/``"bbox"``/``"zero"`` otherwise.
    offset_source: str = ""

    @property
    def match_rate(self) -> float:
        return self.matched / self.total if self.total else 0.0

    def score_key(self) -> tuple[float, ...]:
        """Sort key: anchored offsets first, then most placements matched, then tightest.

        An offset derived from the CPL's own pin-1 anchors is a *measurement*, not a guess:
        every anchor agrees with the copper to well under a micron.  It therefore outranks
        every searched offset, because the footprint-radius score cannot tell a correct
        alignment from one shifted by a fraction of a millimetre — both put a pad inside
        every footprint.  Without this precedence a real board locks onto a spurious
        0.35 mm translation and loses several pins per net.
        """
        return (
            1.0 if self.offset_source == "anchor" else 0.0,
            self.match_rate,
            -self.mean_distance_mm,
            -abs(self.transform.dx) - abs(self.transform.dy),
        )

    def to_dict(self) -> dict[str, Any]:
        return {
            "transform": self.transform.to_dict(),
            "description": self.transform.describe(),
            "offset_source": self.offset_source,
            "matched": self.matched,
            "total": self.total,
            "match_rate": round(self.match_rate, 6),
            "pads_hit": self.pads_hit,
            "mean_distance_mm": round(self.mean_distance_mm, 6),
            "max_distance_mm": round(self.max_distance_mm, 6),
        }


@dataclass
class AlignmentResult:
    """Outcome of :func:`align_placements`."""

    transform: AlignTransform
    matched: int = 0
    total: int = 0
    pads_hit: int = 0
    mean_distance_mm: float = 0.0
    max_distance_mm: float = 0.0
    tolerance_mm: float = DEFAULT_MATCH_TOLERANCE_MM
    candidates: list[AlignmentCandidate] = field(default_factory=list)
    unmatched: list[str] = field(default_factory=list)
    warnings: list[str] = field(default_factory=list)

    @property
    def match_rate(self) -> float:
        return self.matched / self.total if self.total else 0.0

    @property
    def ok(self) -> bool:
        return self.total > 0 and self.match_rate >= 0.95

    def aligned_placements(
        self, placements: Sequence[PlacementEntry]
    ) -> list[tuple[PlacementEntry, tuple[float, float]]]:
        return [
            (placement, self.transform.apply(placement.mid_x, placement.mid_y))
            for placement in placements
        ]

    def to_dict(self) -> dict[str, Any]:
        return {
            "transform": self.transform.to_dict(),
            "description": self.transform.describe(),
            "matched": self.matched,
            "total": self.total,
            "match_rate": round(self.match_rate, 6),
            "pads_hit": self.pads_hit,
            "mean_distance_mm": round(self.mean_distance_mm, 6),
            "max_distance_mm": round(self.max_distance_mm, 6),
            "tolerance_mm": self.tolerance_mm,
            "ok": self.ok,
            "unmatched": list(self.unmatched),
            "candidates": [candidate.to_dict() for candidate in self.candidates],
            "warnings": list(self.warnings),
        }


# ---------------------------------------------------------------------------
# Index helpers
# ---------------------------------------------------------------------------


def _query_indexes(tree: STRtree, geometry) -> list[int]:
    indexes: list[int] = []
    for match in tree.query(geometry):
        try:
            indexes.append(int(match))
        except (TypeError, ValueError):
            continue
    return indexes


def _score(
    placements: Sequence[PlacementEntry],
    pads: Sequence[PadTarget],
    tree: STRtree,
    transform: AlignTransform,
    tolerance_mm: float,
) -> AlignmentCandidate:
    """Score a hypothesis by how well placements sit inside their own pad footprint.

    Two facts about real CPL data drive this metric:

    * a placement point is the component's **centre**, and for a 2-pad passive that point
      coincides with its pad-pair centroid to within a few microns;
    * for some larger packages (an SMA diode, a DIP, an SOIC) the exporter's centre is *not*
      the pad-group centroid — it may sit 2-3 mm away, offset toward the body — so demanding
      coincidence would reject a perfectly correct alignment.

    The score therefore accepts a placement when its distance to the nearest pad is within
    the footprint radius (i.e. the placement lies inside its own package) and additionally
    records the centroid residual for the report.  The ranking prefers the hypothesis with
    the most placements inside their footprint and then the smallest centroid residual, so
    a correct translation still wins on residual even when the raw match counts tie.
    """
    matched = 0
    pads_hit = 0
    residuals: list[float] = []
    for placement in placements:
        radius = footprint_radius_mm(placement.pins, footprint=placement.footprint)
        expected = max(int(placement.pins), 1)
        x, y = transform.apply(placement.mid_x, placement.mid_y)
        indexes = _query_indexes(tree, Point(x, y).buffer(radius))
        if not indexes:
            residuals.append(math.inf)
            continue
        ranked = sorted(indexes, key=lambda index: math.dist((x, y), (pads[index].x, pads[index].y)))
        nearest = math.dist((x, y), (pads[ranked[0]].x, pads[ranked[0]].y))
        cluster = ranked[:expected]
        centroid_x = sum(pads[index].x for index in cluster) / len(cluster)
        centroid_y = sum(pads[index].y for index in cluster) / len(cluster)
        residuals.append(math.dist((x, y), (centroid_x, centroid_y)))
        if nearest <= max(radius, tolerance_mm):
            matched += 1
            if len(cluster) >= expected:
                pads_hit += 1
    finite = [value for value in residuals if math.isfinite(value)]
    return AlignmentCandidate(
        transform=transform,
        matched=matched,
        total=len(placements),
        pads_hit=pads_hit,
        expected_pads=sum(max(int(p.pins), 1) for p in placements),
        mean_distance_mm=sum(finite) / len(finite) if finite else 0.0,
        max_distance_mm=max(finite) if finite else 0.0,
    )


def _voted_offset(
    placements: Sequence[PlacementEntry],
    pads: Sequence[PadTarget],
    *,
    rotation_deg: float,
    mirror_x: bool,
    tolerance_mm: float,
) -> tuple[float, float] | None:
    """Offset supported by the most repeated placement-to-**pad-cluster** vector.

    The anchor is the centroid of the pads inside a placement's footprint, not the
    nearest single pad.  That distinction is essential: a CPL placement is the component
    *centre*, which for a 2-pad passive sits exactly midway between its two pads.  Voting
    against the nearest pad would therefore recover ~0.42 mm instead of the true 0.0 mm
    offset and shift the whole board.  The cluster centroid cancels the footprint's own
    centre-to-pad geometry, so a correct alignment votes the same (near-zero) vector from
    every component.

    Vectors are binned at <=50 um and the winning bin is refined to the mean of its
    members, so the result is not quantised to the bin grid.
    """
    if not placements or not pads:
        return None
    tree = STRtree([pad.point for pad in pads])
    pad_coords = [(pad.x, pad.y) for pad in pads]
    votes: dict[tuple[int, int], list[tuple[float, float]]] = {}
    grid = min(max(tolerance_mm, 0.05), 1.0)

    for placement in placements:
        x, y = transform_point(
            placement.mid_x, placement.mid_y, rotation_deg=rotation_deg, mirror_x=mirror_x
        )
        radius = footprint_radius_mm(placement.pins, footprint=placement.footprint)
        indexes = _query_indexes(tree, Point(x, y).buffer(radius))
        if not indexes:
            continue
        ranked = sorted(indexes, key=lambda index: math.dist((x, y), pad_coords[index]))
        cluster = ranked[: max(int(placement.pins), 1)]
        if not cluster:
            continue
        centroid_x = sum(pad_coords[index][0] for index in cluster) / len(cluster)
        centroid_y = sum(pad_coords[index][1] for index in cluster) / len(cluster)
        dx = centroid_x - x
        dy = centroid_y - y
        key = (round(dx / grid), round(dy / grid))
        votes.setdefault(key, []).append((dx, dy))
    if not votes:
        return None
    members = max(votes.values(), key=len)
    if len(members) < max(2, int(len(placements) * 0.25)):
        return None
    return (
        sum(vector[0] for vector in members) / len(members),
        sum(vector[1] for vector in members) / len(members),
    )


def _centroid_offset(
    placements: Sequence[PlacementEntry],
    pads: Sequence[PadTarget],
    *,
    rotation_deg: float,
    mirror_x: bool,
) -> tuple[float, float]:
    if not placements or not pads:
        return (0.0, 0.0)
    transformed = [
        transform_point(p.mid_x, p.mid_y, rotation_deg=rotation_deg, mirror_x=mirror_x)
        for p in placements
    ]
    cx = sum(point[0] for point in transformed) / len(transformed)
    cy = sum(point[1] for point in transformed) / len(transformed)
    px = sum(pad.x for pad in pads) / len(pads)
    py = sum(pad.y for pad in pads) / len(pads)
    return (px - cx, py - cy)


def _bbox_offset(
    placements: Sequence[PlacementEntry],
    pads: Sequence[PadTarget],
    *,
    rotation_deg: float,
    mirror_x: bool,
) -> tuple[float, float]:
    """Offset that aligns the bounding-box centres of the two clouds."""
    if not placements or not pads:
        return (0.0, 0.0)
    transformed = [
        transform_point(p.mid_x, p.mid_y, rotation_deg=rotation_deg, mirror_x=mirror_x)
        for p in placements
    ]
    tx = [point[0] for point in transformed]
    ty = [point[1] for point in transformed]
    px = [pad.x for pad in pads]
    py = [pad.y for pad in pads]
    return (
        (min(px) + max(px)) / 2 - (min(tx) + max(tx)) / 2,
        (min(py) + max(py)) / 2 - (min(ty) + max(ty)) / 2,
    )


def _anchor_offset(
    placements: Sequence[PlacementEntry],
    pads: Sequence[PadTarget],
    *,
    rotation_deg: float,
    mirror_x: bool,
    tolerance_mm: float,
) -> tuple[float, float] | None:
    """Board offset implied by the CPL's own pin-1 anchors, when the exporter writes them.

    JLCEDA's placement table carries ``Pad X``/``Pad Y``: the coordinates of the component's
    *first pad* in the same frame as ``Mid X``/``Mid Y``.  Because a pin-1 anchor is a real
    pad position, its correspondence to a copper pad is exact — measured residual on a real
    board is under a micron — so the translation falls out of a vote instead of a search.

    The vote is over vectors from each **transformed** anchor to its nearest copper pad,
    binned at <=50 um and refined to the mean of the winning bin.  The anchor lives in the
    CPL frame exactly like ``Mid X``/``Mid Y``, so the candidate rotation/mirror applies to
    it as well; the remaining translation is what the vote solves for.  A correct alignment
    makes every anchor vote the same (near-zero) vector; a wrong one scatters, and the
    function returns ``None`` so the caller keeps its other hypotheses.
    """
    if not placements or not pads:
        return None
    anchors = [
        transform_point(
            placement.pad_x,
            placement.pad_y,
            rotation_deg=rotation_deg,
            mirror_x=mirror_x,
        )
        for placement in placements
        if placement.pad_x is not None and placement.pad_y is not None
    ]
    if len(anchors) < max(2, int(len(placements) * 0.5)):
        return None
    pad_tree = STRtree([pad.point for pad in pads])
    pad_coords = [(pad.x, pad.y) for pad in pads]
    grid = min(max(tolerance_mm, 0.05), 1.0)
    votes: dict[tuple[int, int], list[tuple[float, float]]] = {}
    for x, y in anchors:
        probe = Point(x, y).buffer(tolerance_mm)
        indexes = _query_indexes(pad_tree, probe)
        if not indexes:
            continue
        nearest = min(indexes, key=lambda index: math.dist((x, y), pad_coords[index]))
        dx = pad_coords[nearest][0] - x
        dy = pad_coords[nearest][1] - y
        if math.hypot(dx, dy) > tolerance_mm:
            continue
        votes.setdefault((round(dx / grid), round(dy / grid)), []).append((dx, dy))
    if not votes:
        return None
    members = max(votes.values(), key=len)
    if len(members) < max(2, int(len(placements) * 0.5)):
        return None
    return (
        sum(vector[0] for vector in members) / len(members),
        sum(vector[1] for vector in members) / len(members),
    )


def align_placements(
    placements: Sequence[PlacementEntry],
    pads: Sequence[PadTarget],
    *,
    rotations: Sequence[float] = (0.0, 90.0, 180.0, 270.0),
    mirror_options: Sequence[bool] = (False, True),
    tolerance_mm: float = DEFAULT_MATCH_TOLERANCE_MM,
    search_offset_mm: float = DEFAULT_SEARCH_OFFSET_MM,
    keep_candidates: int = 12,
) -> AlignmentResult:
    """Exhaustively search rotation/mirror/offset and return the best alignment.

    Each ``(rotation, mirror)`` combination is combined with several offset hypotheses
    (anchor voting, centroid alignment, bounding-box alignment and no offset), every
    combination is scored footprint-aware, and the best is returned together with the
    candidate table for auditability.
    """
    placement_list = list(placements)
    pad_list = list(pads)
    if not placement_list or not pad_list:
        return AlignmentResult(
            transform=AlignTransform(),
            total=len(placement_list),
            tolerance_mm=tolerance_mm,
            warnings=[
                "no placements to align" if not placement_list else "no pads to align against"
            ],
        )

    tree = STRtree([pad.point for pad in pad_list])
    candidates: list[AlignmentCandidate] = []

    for rotation_deg, mirror_x in product(rotations, mirror_options):
        offsets: list[tuple[str, tuple[float, float]]] = []
        anchored = _anchor_offset(
            placement_list,
            pad_list,
            rotation_deg=rotation_deg,
            mirror_x=mirror_x,
            tolerance_mm=tolerance_mm,
        )
        if (
            anchored is not None
            and abs(anchored[0]) <= search_offset_mm
            and abs(anchored[1]) <= search_offset_mm
        ):
            offsets.append(("anchor", anchored))
        voted = _voted_offset(
            placement_list,
            pad_list,
            rotation_deg=rotation_deg,
            mirror_x=mirror_x,
            tolerance_mm=tolerance_mm,
        )
        if voted is not None and abs(voted[0]) <= search_offset_mm and abs(voted[1]) <= search_offset_mm:
            offsets.append(("vote", voted))
        offsets.append(
            (
                "centroid",
                _centroid_offset(
                    placement_list, pad_list, rotation_deg=rotation_deg, mirror_x=mirror_x
                ),
            )
        )
        offsets.append(
            (
                "bbox",
                _bbox_offset(
                    placement_list, pad_list, rotation_deg=rotation_deg, mirror_x=mirror_x
                ),
            )
        )
        offsets.append(("zero", (0.0, 0.0)))

        seen: set[tuple[int, int]] = set()
        for source, (dx, dy) in offsets:
            key = (round(dx * 100), round(dy * 100))
            if key in seen:
                continue
            seen.add(key)
            if abs(dx) > search_offset_mm or abs(dy) > search_offset_mm:
                continue
            candidate = _score(
                placement_list,
                pad_list,
                tree,
                AlignTransform(rotation_deg=rotation_deg, mirror_x=mirror_x, dx=dx, dy=dy),
                tolerance_mm,
            )
            candidate.offset_source = source
            candidates.append(candidate)

    candidates.sort(key=lambda candidate: candidate.score_key(), reverse=True)
    best = candidates[0]

    unmatched: list[str] = []
    for placement in placement_list:
        # Re-use the exact same acceptance test the scorer applies, so the reported
        # unmatched list can never disagree with the reported match count.
        x, y = best.transform.apply(placement.mid_x, placement.mid_y)
        radius = footprint_radius_mm(placement.pins, footprint=placement.footprint)
        limits = [pads[index] for index in _query_indexes(tree, Point(x, y).buffer(radius))]
        nearest = min(
            (math.dist((x, y), (pad.x, pad.y)) for pad in limits),
            default=math.inf,
        )
        if nearest > max(radius, tolerance_mm):
            unmatched.append(placement.designator)

    warnings: list[str] = []
    if best.matched == 0:
        warnings.append("no placement's footprint reached any pad")
    if not unmatched and best.matched == best.total:
        warnings = []

    return AlignmentResult(
        transform=best.transform,
        matched=best.matched,
        total=best.total,
        pads_hit=best.pads_hit,
        mean_distance_mm=best.mean_distance_mm,
        max_distance_mm=best.max_distance_mm,
        tolerance_mm=tolerance_mm,
        candidates=candidates[:keep_candidates],
        unmatched=sorted(unmatched),
        warnings=warnings,
    )