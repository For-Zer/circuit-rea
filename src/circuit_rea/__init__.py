"""CircuitREA: evidence-driven circuit reverse-engineering from manufacturing files."""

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

__version__ = "0.1.0"

__all__ = [
    "BomEntry",
    "LayerRole",
    "ManufacturingPackage",
    "PackageFile",
    "PackageIngestError",
    "PlacementEntry",
    "classify_text",
    "discover_package",
    "parse_bom",
    "parse_cpl",
    "parse_length_mm",
    "read_tabular",
]