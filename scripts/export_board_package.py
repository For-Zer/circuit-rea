"""Export a clean manufacturing package + truth netlist from a project (read-only).

This is the *fixture generator* for CircuitREA's real-board acceptance test: it opens a
project in a headless CLI session, exports Gerber + drill + BOM + CPL and the JLCEDA
netlist, and writes them into a directory.  Nothing is written back into the project.

The Gerber export deliberately sets ``flyingProbeTestingFile: false`` so the resulting
package contains **no test-point file at all**.  That is what makes the package a fair
fixture for the geometric reconstruction path: it cannot silently fall back to the fab's
electrical-test data, so the F1 it achieves is the connectivity it actually recovered
from copper.

Usage:
    python scripts/export_board_package.py \
        --board C:/Users/Admin/Documents/LCEDA-Pro/projects/_tmp/quickstart.eprj2 \
        --out   tests/data/quickstart_export
"""

from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent.parent / "src"))

from eda_core.cli import EdaCliClient  # noqa: E402

#: Everything the export needs, in one invocation.  The code is a function body: it may
#: ``await`` and must ``return`` a JSON-serialisable value.
JS_EXPORT = r"""
const out = { warnings: [], written: {}, timeline: [] };
const t0 = Date.now();

const poll = async () => { try { return await eda.dmt_Project.getReadyState(); } catch (e) { return 'error'; } };
let state = await poll();
for (let i = 0; i < 100 && state !== 'ready'; i++) {
  await new Promise((r) => setTimeout(r, 300));
  state = await poll();
}
out.state = state;
let treeReady = false;
for (let attempt = 0; attempt < 3 && !treeReady; attempt++) {
  try { treeReady = await eda.dmt_Project.waitForReady(undefined, 60000); }
  catch (e) { out.warnings.push('waitForReady: ' + String(e)); }
}
out.treeReady = treeReady;
const info = await eda.dmt_Project.getCurrentProjectInfo();
if (!info || !info.uuid) throw new Error('no project open (state=' + state + ')');
out.project = { uuid: info.uuid, friendlyName: info.friendlyName };

const pcbs = await eda.dmt_Pcb.getAllPcbsInfo();
if (!pcbs || !pcbs.length) throw new Error('project has no PCB (nothing to export)');
const pcb = pcbs[0];
out.pcb = { uuid: pcb.uuid, name: pcb.name };
const pcbTab = await eda.dmt_EditorControl.openDocument(pcb.uuid);
if (pcbTab) await eda.dmt_EditorControl.waitForDocumentReady(pcbTab, 60000);
out.timeline.push(['pcbReady', Date.now() - t0]);

// Write one exported file into the caller's directory.  ``uri`` ending in '/' is a
// directory; the CLI session created by `open` is allowed to write there.
const dir = __CLI__.args.outDir.replace(/\/+$/, '') + '/';
const write = async (name, file) => {
  if (!file) throw new Error('export produced no data for ' + name);
  const ok = await eda.sys_FileSystem.saveFileToFileSystem(dir, file, name);
  if (!ok) throw new Error('saveFileToFileSystem refused ' + name + ' at ' + dir);
  out.written[name] = file.size || 0;
  return ok;
};

// Gerber + drill.  flyingProbeTestingFile is explicitly OFF: a cleaner package that
// cannot leak the fab's connectivity data into the geometry-only test.
const gerberFile = await eda.pcb_ManufactureData.getGerberFile(
  'Gerber',
  false,
  'mm',
  { integerNumber: 4, decimalNumber: 5 },
  { metallicDrillingInformation: true, nonMetallicDrillingInformation: true, drillTable: false, flyingProbeTestingFile: false }
);
await write('Gerber.zip', gerberFile);
out.timeline.push(['gerber', Date.now() - t0]);

const pnpFile = await eda.pcb_ManufactureData.getPickAndPlaceFile('CPL', 'xlsx', 'mm');
await write('CPL.xlsx', pnpFile);
out.timeline.push(['cpl', Date.now() - t0]);

const bomFile = await eda.pcb_ManufactureData.getBomFile('BOM', 'xlsx');
await write('BOM.xlsx', bomFile);
out.timeline.push(['bom', Date.now() - t0]);

// Truth netlist: the schematic's own netlist is the authority.  Activate a schematic
// page first so the schematic document is the active one (getNetlist reads the active
// document), then wait for the read model to settle.
let truth = null;
const pages = (await eda.dmt_Schematic.getAllSchematicPagesInfo()) || [];
if (pages.length) {
  const pageTab = await eda.dmt_EditorControl.openDocument(pages[0].uuid);
  if (pageTab) await eda.dmt_EditorControl.waitForDocumentReady(pageTab, 60000);
  try {
    await eda.sch_Document.waitForAllDocsConsistent({ timeoutMs: 60000 });
    const raw = await eda.sch_Netlist.getNetlist('JLCEDA');
    truth = typeof raw === 'string' ? raw : JSON.stringify(raw);
    out.truthSource = 'schematic';
  } catch (e) { out.warnings.push('sch netlist: ' + String(e)); }
}
if (!truth || !truth.trim().length || truth.trim() === '""') {
  truth = null;
  out.warnings.push('schematic netlist unavailable; falling back to the PCB netlist');
}
if (!truth) {
  const pcbNet = await eda.pcb_Net.getNetlist();
  truth = typeof pcbNet === 'string' ? pcbNet : JSON.stringify(pcbNet);
  out.truthSource = 'pcb';
}
out.truthLength = truth ? truth.length : 0;
out.truth = truth;
out.timeline.push(['netlist', Date.now() - t0]);
out.elapsedMs = Date.now() - t0;
return out;
"""


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--board", required=True, help="project path (.eprj2 / .eprj3 / .eprj)")
    parser.add_argument("--out", required=True, help="directory to write the package into")
    parser.add_argument("--exe", default=None, help="explicit lceda-pro executable")
    args = parser.parse_args()

    board = args.board.replace("\\", "/")
    out_dir = Path(args.out).resolve()
    out_dir.mkdir(parents=True, exist_ok=True)
    cli = EdaCliClient.detect(args.exe)
    print(f"CLI: {cli.executable}")
    print(f"Board: {board}")
    print(f"Out: {out_dir.as_posix()}")

    session = cli.open_session(path=board, headless=True)
    print(f"session: {session['sessionId']}")
    try:
        result = cli.invoke(
            session["sessionId"],
            JS_EXPORT,
            args={"outDir": out_dir.as_posix()},
            timeout_ms=300000,
        )
    finally:
        cli.close_all_opened()

    truth = result.pop("truth", None)
    summary = {key: value for key, value in result.items() if key != "warnings"}
    summary["warnings"] = result.get("warnings")
    print(json.dumps(summary, ensure_ascii=False, indent=1))

    if not truth:
        print("RESULT: FAIL no truth netlist exported")
        return 1
    truth_path = out_dir / "netlist_truth.json"
    truth_path.write_text(truth, encoding="utf-8")
    print(f"wrote {truth_path.name} ({truth_path.stat().st_size} bytes)")

    missing = [name for name in ("Gerber.zip", "BOM.xlsx", "CPL.xlsx") if not (out_dir / name).exists()]
    if missing:
        print(f"RESULT: FAIL missing exports: {missing}")
        return 1
    print("RESULT: PASS")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())