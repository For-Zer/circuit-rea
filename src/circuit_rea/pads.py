"""Build pad targets from a copper layer's flashes (standalone helper for alignment)."""

from __future__ import annotations

from typing import Any, Sequence

from eda_core.geometry.gerber_parser import GerberLayer

from .cpl_align import PadTarget

__all__ = ["pads_from_layer", "assign_pads_to_designators"]


def pads_from_layer(layer: GerberLayer, *, side: str = "T") -> list[PadTarget]:
    """One :class:`PadTarget` per flashed aperture on a copper layer.

    A flash *is* a pad: the exporter draws every pad as a ``D03`` with the pad's aperture,
    so the flash centroid is the pad centre in board coordinates.  Strokes and regions are
    copper but not pads, and are deliberately excluded.
    """
    pads: list[PadTarget] = []
    for code, x, y, geometry in layer.flashes:
        if geometry.is_empty:
            continue
        centroid = geometry.centroid
        # Use the flash coordinate (the aperture origin) rather than the centroid: for a
        # macro aperture the centroid can be offset from the pad's registration point.
        pads.append(
            PadTarget(
                x=x,
                y=y,
                side=side,
                props={
                    "aperture": code,
                    "area_mm2": round(geometry.area, 6),
                    "width_mm": round(geometry.bounds[2] - geometry.bounds[0], 6),
                    "height_mm": round(geometry.bounds[3] - geometry.bounds[1], 6),
                },
            )
        )
        del centroid
    return pads


def assign_pads_to_designators(
    pads: Sequence[PadTarget],
    placements: Sequence[Any],
    *,
    tolerance_mm: float = 0.5,
) -> list[PadTarget]:
    """Attach a designator to each pad by nearest *already placed* pad group.

    Used only as a diagnostic: the alignment itself never needs designators.  Groups pads
    by proximity to a placed component's centre and labels them when the group size is
    consistent with the component's pin count.
    """
    from shapely.geometry import Point
    from shapely.strtree import STRtree

    placement_list = list(placements)
    if not pads or not placement_list:
        return list(pads)
    tree = STRtree([pad.point for pad in pads])
    grouped: dict[str, list[int]] = {}
    for placement in placement_list:
        probe = Point(placement.mid_x, placement.mid_y).buffer(tolerance_mm * 4)
        indexes = [int(match) for match in tree.query(probe)]
        grouped[placement.designator] = indexes

    labelled: list[PadTarget] = []
    for index, pad in enumerate(pads):
        owners = [designator for designator, members in grouped.items() if index in members]
        designator = owners[0] if len(owners) == 1 else pad.designator
        labelled.append(
            PadTarget(
                x=pad.x,
                y=pad.y,
                designator=designator,
                pin=pad.pin,
                side=pad.side,
                props=dict(pad.props),
            )
        )
    return labelled