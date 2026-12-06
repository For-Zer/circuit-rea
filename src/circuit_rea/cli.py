"""Command-line entry point: ``python -m circuit_rea analyze``.

Typical use on a real package::

    python -m circuit_rea analyze \
        --prod-dir C:/Users/Admin/Documents/LCEDA-Pro/projects/呼吸灯板-555/export \
        --out output/555 \
        --truth-eprj3 C:/Users/Admin/Documents/LCEDA-Pro/projects/呼吸灯板-555/呼吸灯板-555.eprj3

The reported netlist is always reconstructed from **copper geometry**, so the same command
works on a package exported by any EDA tool.  JLCEDA's ``FlyingProbeTesting.json`` is used
as an independent cross-check only (``--probe cross-check``, the default); pass
``--probe ignore`` to measure the geometric path with no side data at all.

It writes a JSON report (alignment, netlist, F1 against the schematic, warnings) and a
single-file interactive HTML viewer, and exits non-zero when the acceptance thresholds are
not met so a CI job or a reviewer can gate on it.
"""

from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path
from typing import Any

from .ingest import PackageIngestError, discover_package
from .reconstruct import (
    ReconstructionResult,
    reconstruct_from_package,
    score_against_schematic,
)
from .viewer import build_viewer_data, write_viewer

__all__ = ["main", "analyze"]

#: Acceptance thresholds from the project's MVP definition.
MIN_PAD_MATCH_RATE = 0.95
#: Connectivity F1 the reconstructed netlist must reach against the project's own netlist.
MIN_CONNECTIVITY_F1 = 0.98


def _viewer_outline(result: ReconstructionResult) -> Any:
    """Trace the board outline for the viewer, if the package carries one."""
    from eda_core.geometry.gerber_parser import parse_gerber_file

    try:
        _top, _bottom, outline_path = result.package.pick_geometry_package()
    except PackageIngestError:
        return None
    if outline_path is None:
        return None
    layer = parse_gerber_file(outline_path)
    return layer.centerline_outline() or layer.outline_polygon()


def _viewer_copper(result: ReconstructionResult) -> dict[str, list[Any]]:
    """Copper geometry per layer, clipped to the board, for the viewer background."""
    from eda_core.geometry.gerber_parser import parse_gerber_file

    from .reconstruct import clip_layer_to_outline, keep_pad_connected_copper

    try:
        top_path, bottom_path, _outline = result.package.pick_geometry_package()
    except PackageIngestError:
        return {}
    outline = _viewer_outline(result)
    copper: dict[str, list[Any]] = {}
    for name, path in (("TOP", top_path), ("BOTTOM", bottom_path)):
        if path is None:
            continue
        layer = parse_gerber_file(path)
        if outline is not None and not outline.is_empty:
            layer = clip_layer_to_outline(layer, outline)
            layer = keep_pad_connected_copper(layer)
        copper[name] = layer.usable_geometry()
    return copper


def analyze(
    prod_dir: str | Path,
    out_dir: str | Path,
    *,
    truth_eprj3: str | Path | None = None,
    truth_json: str | Path | None = None,
    tolerance_mm: float = 0.5,
    title: str | None = None,
    probe_mode: str = "cross_check",
    build_geometry: bool = True,
    rebuild_sch: bool = False,
    explain: bool = False,
    rebuild_project_root: str | Path = "C:/Users/Admin/Documents/LCEDA-Pro/projects",
) -> tuple[dict[str, Any], Path]:
    """Run the full analysis and write the report + viewer.

    ``truth_eprj3`` exports the ground-truth netlist through the live CLI (requires the
    JLCEDA Pro desktop app); ``truth_json`` reads an already-exported netlist so the pipeline
    is usable offline.  Returns ``(report, viewer_path)``.

    ``rebuild_sch`` materialises the reconstructed netlist as a real editable ``.eprj3`` schematic
    and round-trips it: the project is closed, reopened from disk, its netlist exported and scored
    against the input.  ``explain`` writes the evidence-checked module/net explanation.  Both are
    opt-in because they are the slow, editor- and model-touching parts of the pipeline.
    """
    package = discover_package(prod_dir, keep_temp=True)
    try:
        result = reconstruct_from_package(
            package,
            tolerance_mm=tolerance_mm,
            build_geometry=build_geometry,
            probe_mode=probe_mode,
        )

        truth_graph = None
        truth_source: str | None = None
        truth_error: str | None = None
        if truth_eprj3 is not None:
            try:
                from eda_core.cli import EdaCliClient
                from eda_core.netlist import export_netlist_from_project

                cli = EdaCliClient.detect()
                truth_graph = export_netlist_from_project(cli, str(truth_eprj3))
                truth_source = f"eprj3:{truth_eprj3}"
            except Exception as exc:  # noqa: BLE001 - a truth failure must not lose the analysis
                truth_error = f"{type(exc).__name__}: {exc}"
        elif truth_json is not None:
            from eda_core.netlist import parse_jlceda_netlist

            path = Path(truth_json)
            truth_graph = parse_jlceda_netlist(path.read_text(encoding="utf-8"))
            truth_source = f"json:{path}"

        authoritative_report = None
        geometry_report = None
        probe_report = None
        if truth_graph is not None:
            authoritative_report = score_against_schematic(result.netlist, truth_graph)
            if result.geometry is not None:
                geometry_report = score_against_schematic(result.geometry, truth_graph)
            if result.probe_netlist is not None:
                probe_report = score_against_schematic(result.probe_netlist, truth_graph)

        out_path = Path(out_dir)
        out_path.mkdir(parents=True, exist_ok=True)
        viewer_data = build_viewer_data(
            result.netlist,
            title=title or f"CircuitREA · {Path(prod_dir).name}",
            outline=_viewer_outline(result),
            copper=_viewer_copper(result),
        )
        viewer_path = write_viewer(viewer_data, out_path / "viewer.html")

        reported = authoritative_report
        report: dict[str, Any] = {
            "package": {
                "root": str(Path(prod_dir)).replace("\\", "/"),
                "files": [item.to_dict() for item in package.files],
                "bom_count": len(package.bom),
                "placement_count": len(package.placements),
                "warnings": list(package.warnings),
            },
            "method": {
                "primary_path": "copper-geometry",
                "pin_rule": "cpl-pin1-anchor+package-symmetry",
                "probe_mode": probe_mode,
                "probe_used_as": "cross-check evidence only",
            },
            "alignment": result.alignment.to_dict(),
            "pad_match_rate": round(result.alignment.match_rate, 6),
            "netlist": result.netlist.to_dict(),
            "geometry_netlist": result.geometry.to_dict() if result.geometry else None,
            "probe_netlist": result.probe_netlist.to_dict() if result.probe_netlist else None,
            "cross_check": result.cross_check.to_dict() if result.cross_check else None,
            "truth": {
                "source": truth_source,
                "error": truth_error,
                "against_authoritative": authoritative_report.to_dict()
                if authoritative_report
                else None,
                "against_geometry": geometry_report.to_dict() if geometry_report else None,
                "against_probe": probe_report.to_dict() if probe_report else None,
            },
            "warnings": list(result.warnings),
            "viewer": str(viewer_path).replace("\\", "/"),
            "acceptance": {
                "pad_match_rate_ok": result.alignment.match_rate >= MIN_PAD_MATCH_RATE,
                "required_pad_match_rate": MIN_PAD_MATCH_RATE,
                "f1": round(reported.f1, 6) if reported is not None else None,
                "f1_ok": (reported.f1 >= MIN_CONNECTIVITY_F1 - 1e-9)
                if reported is not None
                else None,
                "f1_required": MIN_CONNECTIVITY_F1,
            },
        }
        report_path = out_path / "report.json"

        # Optional: rebuild the schematic (editor round trip) and/or write the explanation.
        if rebuild_sch or explain:
            report["extras"] = _run_extras(
                result.netlist,
                out_path,
                rebuild_sch=rebuild_sch,
                explain=explain,
                project_root=rebuild_project_root,
            )
            if rebuild_sch:
                rebuilt = report["extras"].get("schematic") or {}
                report["acceptance"]["sch_f1"] = rebuilt.get("f1")
                report["acceptance"]["sch_f1_ok"] = rebuilt.get("f1") == 1.0

        report_path.write_text(json.dumps(report, ensure_ascii=False, indent=2), encoding="utf-8")
        report["report_path"] = str(report_path).replace("\\", "/")
        return report, viewer_path
    finally:
        package.close()


def _run_extras(
    netlist: Any,
    out_path: Path,
    *,
    rebuild_sch: bool,
    explain: bool,
    project_root: str | Path,
) -> dict[str, Any]:
    """Run the opt-in editor round trip and the explanation, each recorded separately.

    A failure in one of them must not destroy the base analysis: the report is the product, and these
    are additions to it.  Each error is recorded under its own key instead of bubbling out.
    """
    extras: dict[str, Any] = {}

    if rebuild_sch:
        from .sch_builder import build_and_verify_schematic, write_build_report

        try:
            built = build_and_verify_schematic(netlist, project_root=project_root)
            write_build_report(built, out_path / "schematic_rebuild.json")
            extras["schematic"] = built.to_dict()
            extras["schematic"]["report"] = str(out_path / "schematic_rebuild.json").replace(
                "\\", "/"
            )
        except Exception as exc:  # noqa: BLE001 - recorded, never fatal to the analysis
            extras["schematic"] = {
                "error": f"{type(exc).__name__}: {exc}",
                "f1": None,
            }

    if explain:
        from .ai_explain import generate_explanation, write_explanation

        try:
            explanation = generate_explanation(netlist)
            path = write_explanation(explanation, out_path / "explain.json")
            extras["explain"] = explanation.to_dict()
            extras["explain"]["path"] = str(path).replace("\\", "/")
        except Exception as exc:  # noqa: BLE001 - recorded, never fatal to the analysis
            extras["explain"] = {"error": f"{type(exc).__name__}: {exc}"}

    return extras


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(
        prog="python -m circuit_rea",
        description="Reconstruct a physical netlist from a manufacturing package.",
    )
    sub = parser.add_subparsers(dest="command", required=True)

    analyze_cmd = sub.add_parser("analyze", help="run the full analysis on a package")
    analyze_cmd.add_argument("--prod-dir", required=True, help="production package directory")
    analyze_cmd.add_argument("--out", required=True, help="output directory")
    analyze_cmd.add_argument(
        "--truth-eprj3",
        default=None,
        help="project .eprj3 to export the ground-truth netlist from (needs the desktop app)",
    )
    analyze_cmd.add_argument(
        "--truth-json", default=None, help="already-exported JLCEDA netlist JSON (offline)"
    )
    analyze_cmd.add_argument("--tolerance-mm", type=float, default=0.5)
    analyze_cmd.add_argument("--title", default=None)
    analyze_cmd.add_argument(
        "--probe",
        choices=("cross-check", "ignore"),
        default="cross-check",
        help=(
            "JLCEDA flying-probe data: 'cross-check' (default) reports it as independent "
            "evidence; 'ignore' never reads it, which is the honest setting for measuring "
            "the geometry-only path"
        ),
    )
    analyze_cmd.add_argument(
        "--no-geometry",
        action="store_true",
        help="skip the geometric reconstruction (debugging aid; not the product path)",
    )
    analyze_cmd.add_argument(
        "--rebuild-sch",
        action="store_true",
        help=(
            "rebuild an editable .eprj3 schematic from the reconstructed netlist and verify it by "
            "reopening the project from disk and scoring netlist F1 (needs the desktop app)"
        ),
    )
    analyze_cmd.add_argument(
        "--explain",
        action="store_true",
        help="write an evidence-checked functional-module and net-naming explanation (explain.json)",
    )
    analyze_cmd.add_argument(
        "--project-root",
        default="C:/Users/Admin/Documents/LCEDA-Pro/projects",
        help="editor project root used when --rebuild-sch creates the rebuilt project",
    )

    args = parser.parse_args(argv)
    if args.command != "analyze":  # pragma: no cover - argparse guarantees the subcommand
        parser.error(f"unknown command {args.command!r}")

    try:
        report, viewer_path = analyze(
            args.prod_dir,
            args.out,
            truth_eprj3=args.truth_eprj3,
            truth_json=args.truth_json,
            tolerance_mm=args.tolerance_mm,
            title=args.title,
            probe_mode=args.probe.replace("-", "_"),
            build_geometry=not args.no_geometry,
            rebuild_sch=args.rebuild_sch,
            explain=args.explain,
            rebuild_project_root=args.project_root,
        )
    except PackageIngestError as exc:
        print(f"error: {exc}", file=sys.stderr)
        return 2

    alignment = report["alignment"]
    netlist = report["netlist"]
    truth = report["truth"]
    acceptance = report["acceptance"]
    rebuild_sch_requested = bool(getattr(args, "rebuild_sch", False))

    print(f"package           : {report['package']['root']}")
    print(f"method            : {report['method']['primary_path']} "
          f"(pin rule: {report['method']['pin_rule']}, probe: {report['method']['probe_mode']})")
    print(f"placements        : {report['package']['placement_count']}")
    print(f"pad match rate    : {report['pad_match_rate']:.1%} "
          f"({alignment['matched']}/{alignment['total']})")
    print(f"transform         : {alignment['description']}")
    print(f"netlist           : {netlist['origin']} — "
          f"{len(netlist['components'])} components, {netlist['pad_count']} pads")
    if report["cross_check"]:
        cross = report["cross_check"]
        print(f"probe cross-check : F1={cross['f1']:.4f} "
              f"(P={cross['precision']:.4f} R={cross['recall']:.4f}) [evidence only]")
    if truth["source"]:
        against = truth["against_authoritative"] or {}
        print(f"truth source      : {truth['source']}")
        print(f"F1 vs schematic   : {against.get('f1', float('nan')):.4f} "
              f"(P={against.get('precision', 0):.4f} R={against.get('recall', 0):.4f})")
        print(f"missing / extra   : {len(against.get('missing_connections', []))} / "
              f"{len(against.get('extra_connections', []))}")
    elif truth["error"]:
        print(f"truth error       : {truth['error']}")
    print(f"viewer            : {viewer_path}")
    print(f"report            : {report['report_path']}")

    extras = report.get("extras") or {}
    if "schematic" in extras:
        rebuilt = extras["schematic"]
        if rebuilt.get("error"):
            print(f"schematic rebuild : FAILED — {rebuilt['error']}")
        else:
            print(f"schematic rebuild : {rebuilt['eprj3_path']}")
            print(f"  placed/wired    : {len(rebuilt['placed'])} part(s), "
                  f"{rebuilt['wire_segments']} wire(s), {rebuilt['net_labels']} named net(s)")
            print(f"  reopen netlist  : F1={rebuilt['f1']:.4f} "
                  f"(P={(rebuilt['f1_detail'] or {}).get('precision', 0):.4f} "
                  f"R={(rebuilt['f1_detail'] or {}).get('recall', 0):.4f})")
    if "explain" in extras:
        explanation = extras["explain"]
        if explanation.get("error"):
            print(f"explanation       : FAILED — {explanation['error']}")
        else:
            validation = explanation.get("validation") or {}
            print(f"explanation       : {len(explanation['modules'])} module(s), "
                  f"{len(explanation['net_names'])} named net(s) "
                  f"[{explanation['source']}] -> {explanation['path']}")
            print(f"  evidence check  : kept {validation.get('kept')}, "
                  f"dropped {len(validation.get('dropped', {}).get('modules', []))} module(s) / "
                  f"{len(validation.get('dropped', {}).get('net_names', []))} net name(s)")

    ok = acceptance["pad_match_rate_ok"] and (acceptance["f1_ok"] is not False)
    if truth["error"]:
        ok = ok and acceptance["f1_ok"] is None
    if rebuild_sch_requested:
        ok = ok and (report["acceptance"].get("sch_f1") == 1.0)
    print(f"\nRESULT: {'PASS' if ok else 'FAIL'}")
    return 0 if ok else 1


if __name__ == "__main__":
    raise SystemExit(main())