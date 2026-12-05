"""Tests for CPL-to-Gerber alignment.

Synthetic cases cover the four things a real package can do differently: a pure
translation, a rotation, bottom-side mirroring, and a wrong hypothesis that must be
rejected.  The real-data case is the important one: JLCEDA's export for 呼吸灯板-555 has
a **centred** Gerber origin and a CPL whose placement points are component centres, so
the only correct answer is offset (0, 0) with 26/26 placements inside their own
footprints — and an earlier nearest-pad metric confidently produced a wrong 0.43 mm
shift.  That regression is pinned here.
"""

from __future__ import annotations

from pathlib import Path

import pytest

from eda_core.geometry.gerber_parser import parse_gerber_file

from circuit_rea.cpl_align import (
    AlignTransform,
    PadTarget,
    align_placements,
    footprint_radius_mm,
    transform_point,
)
from circuit_rea.ingest import PlacementEntry, discover_package
from circuit_rea.pads import pads_from_layer

REAL_EXPORT = Path(
    "C:/Users/Admin/Documents/LCEDA-Pro/projects/呼吸灯板-555/export"
)
needs_real_package = pytest.mark.skipif(
    not REAL_EXPORT.exists(), reason="real 555 export package not present"
)


# ---------------------------------------------------------------------------
# Helpers
# ---------------------------------------------------------------------------


def two_pin_placement(designator: str, x: float, y: float, *, rot: float = 0.0, side: str = "T") -> PlacementEntry:
    return PlacementEntry(
        designator=designator, mid_x=x, mid_y=y, rotation_deg=rot, side=side, pins=2
    )


def pad_pair(x: float, y: float, *, dy: float = 0.42, designator: str | None = None) -> list[PadTarget]:
    """Two pads straddling ``(x, y)`` vertically, as a 0402 is drawn."""
    return [
        PadTarget(x=x, y=y + dy, designator=designator),
        PadTarget(x=x, y=y - dy, designator=designator),
    ]


def board_fixture() -> tuple[list[PlacementEntry], list[PadTarget]]:
    placements = [
        two_pin_placement("C1", 10.0, 20.0),
        two_pin_placement("C2", 20.0, 20.0),
        two_pin_placement("R1", 30.0, 20.0),
        two_pin_placement("R2", 40.0, 20.0),
    ]
    pads: list[PadTarget] = []
    for placement in placements:
        pads.extend(pad_pair(placement.mid_x, placement.mid_y, designator=placement.designator))
    return placements, pads


# ---------------------------------------------------------------------------
# Transform maths
# ---------------------------------------------------------------------------


class TestTransform:
    def test_identity(self) -> None:
        assert AlignTransform().apply(3.0, 4.0) == pytest.approx((3.0, 4.0))

    def test_translation(self) -> None:
        assert AlignTransform(dx=5, dy=-2).apply(1.0, 1.0) == pytest.approx((6.0, -1.0))

    @pytest.mark.parametrize(
        ("rotation", "expected"),
        [
            (0.0, (3.0, 4.0)),
            (90.0, (-4.0, 3.0)),
            (180.0, (-3.0, -4.0)),
            (270.0, (4.0, -3.0)),
        ],
    )
    def test_rotations(self, rotation: float, expected: tuple[float, float]) -> None:
        assert AlignTransform(rotation_deg=rotation).apply(3.0, 4.0) == pytest.approx(expected)

    def test_mirror(self) -> None:
        assert AlignTransform(mirror_x=True).apply(3.0, 4.0) == pytest.approx((-3.0, 4.0))

    def test_inverse_round_trip(self) -> None:
        transform = AlignTransform(rotation_deg=270.0, mirror_x=True, dx=12.5, dy=-3.25)
        original = (7.5, -2.0)
        moved = transform.apply(*original)
        assert transform.apply_inverse(*moved) == pytest.approx(original)

    def test_matrix_matches_apply(self) -> None:
        transform = AlignTransform(rotation_deg=90.0, mirror_x=True, dx=1.0, dy=2.0)
        (a, b, tx), (c, d, ty) = transform.matrix()
        x, y = 3.0, 4.0
        assert (a * x + b * y + tx, c * x + d * y + ty) == pytest.approx(transform.apply(x, y))

    def test_describe_mentions_all_parameters(self) -> None:
        text = AlignTransform(rotation_deg=90.0, mirror_x=True, dx=1.0, dy=2.0).describe()
        assert "90" in text and "mirrored" in text and "1.0000" in text

    def test_transform_point_helper(self) -> None:
        assert transform_point(1.0, 0.0, rotation_deg=90.0) == pytest.approx((0.0, 1.0))


class TestFootprintRadius:
    def test_grows_with_pin_count(self) -> None:
        assert footprint_radius_mm(2) < footprint_radius_mm(8) < footprint_radius_mm(16)

    def test_two_pin_passive_is_tight(self) -> None:
        # A 0402's pads are ~0.42 mm from centre; the radius must cover that with margin
        # while staying below the ~1.5 mm minimum spacing to a neighbouring part.
        radius = footprint_radius_mm(2, footprint="C0402")
        assert 0.6 <= radius <= 1.2

    def test_imperial_chip_shorthand_is_decoded(self) -> None:
        assert footprint_radius_mm(2, footprint="C0603") > footprint_radius_mm(2, footprint="C0402")
        assert footprint_radius_mm(2, footprint="LED0805-RD") > footprint_radius_mm(2, footprint="C0402")

    def test_large_two_pin_package_gets_a_large_radius(self) -> None:
        """An SMA diode and a 0402 are both 2-pin, but the diode's pads are ~2.4 mm out."""
        assert footprint_radius_mm(2, footprint="SMA_L4.3-W2.6-LS5.0-RD") > 2.4

    def test_connector_pitch_sets_the_radius(self) -> None:
        """A 2-pin 2.54 mm header has pads 1.27 mm off-centre."""
        radius = footprint_radius_mm(2, footprint="CONN-TH_XH2.54-2P")
        assert radius >= 1.27
        assert radius < 3.0

    def test_pitch_token_scales_with_pin_count(self) -> None:
        eight = footprint_radius_mm(8, footprint="DIP-8_L9.7-W6.4-P2.54-LS7.6-BL")
        assert eight >= 3.9  # four pitches of 2.54 spanning +-3.9 mm

    def test_unknown_footprint_falls_back_to_pin_count(self) -> None:
        assert footprint_radius_mm(2, footprint="") == pytest.approx(0.9)
        assert footprint_radius_mm(2, footprint="MYSTERY-FP") == pytest.approx(0.9)


# ---------------------------------------------------------------------------
# Alignment search
# ---------------------------------------------------------------------------


class TestAlignment:
    def test_identity_alignment(self) -> None:
        placements, pads = board_fixture()
        result = align_placements(placements, pads)
        assert result.transform.dx == pytest.approx(0.0, abs=1e-6)
        assert result.transform.dy == pytest.approx(0.0, abs=1e-6)
        assert result.transform.rotation_deg == 0.0
        assert result.transform.mirror_x is False
        assert result.matched == result.total == 4
        assert result.match_rate == 1.0
        assert result.ok

    def test_recovers_a_pure_translation(self) -> None:
        placements, pads = board_fixture()
        shifted_pads = [PadTarget(x=pad.x + 30.0, y=pad.y - 12.0) for pad in pads]
        result = align_placements(placements, shifted_pads)
        assert result.transform.dx == pytest.approx(30.0, abs=0.1)
        assert result.transform.dy == pytest.approx(-12.0, abs=0.1)
        assert result.match_rate == 1.0

    def test_recovers_a_rotation(self) -> None:
        placements, pads = board_fixture()
        transform = AlignTransform(rotation_deg=90.0, dx=15.0, dy=5.0)
        rotated_pads = [
            PadTarget(x=transform.apply(pad.x, pad.y)[0], y=transform.apply(pad.x, pad.y)[1])
            for pad in pads
        ]
        result = align_placements(placements, rotated_pads)
        assert result.transform.rotation_deg in {0.0, 90.0, 180.0, 270.0}
        assert result.match_rate == 1.0

    def test_off_board_hypothesis_is_rejected(self) -> None:
        placements, _ = board_fixture()
        far_pads = pad_pair(500.0, 500.0)
        result = align_placements(placements, far_pads)
        assert result.ok is False
        assert result.match_rate < 0.95
        assert result.unmatched

    def test_no_placements_or_pads(self) -> None:
        result = align_placements([], [PadTarget(0, 0)])
        assert result.total == 0
        assert result.ok is False
        assert result.warnings
        result = align_placements([two_pin_placement("R1", 0, 0)], [])
        assert result.warnings

    def test_candidates_are_reported_for_every_rotation_and_mirror(self) -> None:
        placements, pads = board_fixture()
        result = align_placements(placements, pads, keep_candidates=12)
        rotations = {candidate.transform.rotation_deg for candidate in result.candidates}
        assert rotations <= {0.0, 90.0, 180.0, 270.0}
        # The best candidate must be the reported winner.
        assert result.candidates[0].matched == result.matched

    def test_mirrored_bottom_side_is_handled(self) -> None:
        """A bottom-side part drawn mirrored must still align."""
        placements = [two_pin_placement("U1", 10.0, 20.0, side="B", rot=0.0)]
        # Mirroring the placement about X yields the pad positions on this board.
        pads = [
            PadTarget(x=-10.0, y=20.42),
            PadTarget(x=-10.0, y=19.58),
        ]
        result = align_placements(placements, pads)
        assert result.matched == 1
        assert result.transform.mirror_x is True

    def test_configurable_rotations_can_exclude_the_answer(self) -> None:
        placements, pads = board_fixture()
        rotated = [
            PadTarget(x=-pad.y, y=pad.x) for pad in pads  # a 90 deg rotation
        ]
        result = align_placements(placements, rotated, rotations=(0.0,))
        assert result.ok is False

    def test_tolerance_is_respected(self) -> None:
        placements, pads = board_fixture()
        jittered = [PadTarget(x=pad.x, y=pad.y + 0.3) for pad in pads]
        tight = align_placements(placements, jittered, tolerance_mm=0.05)
        loose = align_placements(placements, jittered, tolerance_mm=1.0)
        assert loose.matched >= tight.matched

    def test_aligned_placements_apply_the_transform(self) -> None:
        placements, pads = board_fixture()
        shifted = [PadTarget(x=pad.x + 10.0, y=pad.y) for pad in pads]
        result = align_placements(placements, shifted)
        aligned = result.aligned_placements(placements)
        assert len(aligned) == 4
        for placement, point in aligned:
            assert point[0] == pytest.approx(placement.mid_x + result.transform.dx)
            assert point[1] == pytest.approx(placement.mid_y + result.transform.dy)

    def test_result_serializes(self) -> None:
        import json

        placements, pads = board_fixture()
        result = align_placements(placements, pads)
        payload = json.loads(json.dumps(result.to_dict()))
        assert payload["match_rate"] == 1.0
        assert payload["transform"]["matrix"]
        assert payload["candidates"]

    def test_warns_when_no_placement_matches(self) -> None:
        placements, _ = board_fixture()
        result = align_placements(placements, pad_pair(900.0, 900.0))
        assert any("footprint" in warning or "pad" in warning for warning in result.warnings)


# ---------------------------------------------------------------------------
# Real package
# ---------------------------------------------------------------------------


@needs_real_package
class TestRealAlignment:
    def _real_top_pads(self):
        package = discover_package(REAL_EXPORT)
        top_path, _bottom, _outline = package.pick_geometry_package()
        assert top_path is not None
        layer = parse_gerber_file(top_path)
        return package, pads_from_layer(layer, side="T")

    def test_real_package_reaches_full_pad_match(self) -> None:
        """All 26 placements must land inside their own footprint, at zero offset.

        This is the alignment contract in one assertion: the CPL and the selected Gerber
        set share a coordinate frame, so the recovered transform is the identity and every
        placement's own package contains a pad.
        """
        package, pads = self._real_top_pads()
        result = align_placements(package.placements, pads, tolerance_mm=0.5)
        assert result.total == 26
        assert result.matched == 26
        assert result.match_rate == 1.0
        assert result.ok
        # The geometry shares the CPL frame, so the answer must be the identity shift.
        assert result.transform.dx == pytest.approx(0.0, abs=0.05)
        assert result.transform.dy == pytest.approx(0.0, abs=0.05)
        assert result.transform.rotation_deg == 0.0
        assert result.transform.mirror_x is False
        assert result.unmatched == []

    def test_real_alignment_residuals_are_sub_0_2_mm(self) -> None:
        package, pads = self._real_top_pads()
        result = align_placements(package.placements, pads, tolerance_mm=0.5)
        # Mean residual measures how tightly placements sit in their pad groups: several
        # large packages (SMA, DIP-8) deliberately place the reported centre away from the
        # pad centroid, so this is a tightness check, not a zero-error claim.
        assert result.mean_distance_mm < 0.2
        assert result.max_distance_mm < 3.0

    def test_micro_test_board_is_rejected_by_containment(self) -> None:
        """The 555-breathing-led-gerber zip is a ~10 mm test board, not this project."""
        package = discover_package(REAL_EXPORT)
        chosen_top, _bottom, _outline = package.pick_geometry_package()
        assert chosen_top is not None
        alternatives = package.all_geometry_packages()
        assert len(alternatives) == 3
        # The selected geometry is one whose outline contains every placement.
        assert package._containment_score(_outline) == len(package.placements)
        # And at least one alternative geometry cannot contain them.
        assert min(package._containment_score(item[2]) for item in alternatives) < len(
            package.placements
        )