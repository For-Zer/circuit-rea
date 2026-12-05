"""CircuitREA: evidence-driven circuit reverse-engineering from manufacturing files."""

from .cpl_align import (
    AlignTransform,
    AlignmentCandidate,
    AlignmentResult,
    PadTarget,
    align_placements,
    footprint_radius_mm,
    transform_point,
)
from .ingest import (
    BomEntry,
    LayerRole,
    ManufacturingPackage,
    PackageFile,
    PackageIngestError,
    PlacementEntry,
    classify_text,
    discover_package,
    parse_bom,
    parse_cpl,
    parse_length_mm,
    read_tabular,
)
from .pads import assign_pads_to_designators, pads_from_layer

__version__ = "0.1.0"

__all__ = [
    "AlignTransform",
    "AlignmentCandidate",
    "AlignmentResult",
    "BomEntry",
    "LayerRole",
    "ManufacturingPackage",
    "PackageFile",
    "PackageIngestError",
    "PadTarget",
    "PlacementEntry",
    "align_placements",
    "assign_pads_to_designators",
    "classify_text",
    "discover_package",
    "footprint_radius_mm",
    "pads_from_layer",
    "parse_bom",
    "parse_cpl",
    "parse_length_mm",
    "read_tabular",
    "transform_point",
]