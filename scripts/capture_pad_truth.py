"""Capture pad-level ground truth from a project's PCB (read-only).

Writes ``pad_truth.json``: one record per PCB pad with its board position in **mm**, the
copper layer, and the pin identity and net the design declares.  It also captures the
outline, the tracks and the pours, so a geometric reconstruction can be diagnosed against
the same facts the editor knows.

The board's own coordinates are mil; the Gerber export of the same board is mm at the
**same** origin, so multiplying by 0.0254 puts both in one frame.  That is what makes this
file usable as truth for a package exported from the same project.

Usage:
    python scripts/capture_pad_truth.py \
        --board C:/Users/.../quickstart.eprj2 \
        --out   tests/data/quickstart_export/pad_truth.json
"""

from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent.parent / "src"))

from eda_core.cli import EdaCliClient  # noqa: E402

JS_CAPTURE = r"""
const out = { warnings: [] };
const poll = async () => { try { return await eda.dmt_Project.getReadyState(); } catch (e) { return 'error'; } };
let state = await poll();
for (let i = 0; i < 100 && state !== 'ready'; i++) {
  await new Promise((r) => setTimeout(r, 300));
  state = await poll();
}
for (let attempt = 0; attempt < 3; attempt++) {
  try { if (await eda.dmt_Project.waitForReady(undefined, 60000)) break; } catch (e) { out.warnings.push(String(e)); }
}
const info = await eda.dmt_Project.getCurrentProjectInfo();
if (!info || !info.uuid) throw new Error('no project open');
out.project = { uuid: info.uuid, friendlyName: info.friendlyName };

const pcbs = await eda.dmt_Pcb.getAllPcbsInfo();
if (!pcbs || !pcbs.length) throw new Error('project has no PCB');
const pcb = pcbs[0];
const tabId = await eda.dmt_EditorControl.openDocument(pcb.uuid);
if (tabId) await eda.dmt_EditorControl.waitForDocumentReady(tabId, 60000);
out.pcb = { uuid: pcb.uuid, name: pcb.name };

// Pad -> owning component (via the component's own pad list) so every pad gets a pin identity.
const components = (await eda.pcb_PrimitiveComponent.getAll()) || [];
const padOwner = {};
for (const comp of components) {
  for (const pad of (comp.pads || [])) {
    if (pad && pad.primitiveId) {
      padOwner[pad.primitiveId] = {
        designator: comp.designator,
        padNumber: pad.padNumber === undefined ? null : String(pad.padNumber),
      };
    }
  }
}
out.components = components.map((comp) => ({
  designator: comp.designator,
  x: comp.x, y: comp.y,
  rotation: comp.rotation,
  layer: comp.layer,
  footprint: comp.footprint ? comp.footprint.name : null,
  pins: (comp.pads || []).length,
}));

const pads = (await eda.pcb_PrimitivePad.getAll()) || [];
out.pads = pads.map((pad) => {
  const owner = padOwner[pad.primitiveId] || null;
  return {
    id: pad.primitiveId,
    x: pad.x, y: pad.y,
    rotation: pad.rotation,
    layer: pad.layer,
    net: pad.net || null,
    padNumber: pad.padNumber === undefined ? null : String(pad.padNumber),
    designator: owner ? owner.designator : null,
    pin: owner && owner.padNumber ? owner.padNumber : (pad.padNumber ? String(pad.padNumber) : null),
    shape: pad.pad ? pad.pad[0] : null,
    hole: pad.hole ? pad.hole[0] : null,
    metallization: pad.metallization,
  };
});

const lines = (await eda.pcb_PrimitiveLine.getAll()) || [];
out.lines = lines.map((line) => ({
  id: line.primitiveId,
  net: line.net || null,
  layer: line.layer,
  x1: line.startX, y1: line.startY, x2: line.endX, y2: line.endY,
  width: line.lineWidth,
}));

const pours = eda.pcb_PrimitivePour ? ((await eda.pcb_PrimitivePour.getAll()) || []) : [];
out.pours = pours.map((pour) => ({
  id: pour.primitiveId,
  net: pour.net || null,
  layer: pour.layer,
  polygon: pour.complexPolygon ? pour.complexPolygon.polygon : null,
}));

const vias = eda.pcb_PrimitiveVia ? ((await eda.pcb_PrimitiveVia.getAll()) || []) : [];
out.vias = vias.map((via) => ({ id: via.primitiveId, net: via.net || null, x: via.x, y: via.y }));

const polylines = eda.pcb_PrimitivePolyline ? ((await eda.pcb_PrimitivePolyline.getAll()) || []) : [];
out.outlines = polylines
  .filter((item) => item && item.layer === 11)
  .map((item) => ({ id: item.primitiveId, polygon: item.polygon ? item.polygon.polygon : null, width: item.lineWidth }));

out.units = 'mil';
return out;
"""


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--board", required=True)
    parser.add_argument("--out", required=True)
    args = parser.parse_args()
    cli = EdaCliClient.detect()
    session = cli.open_session(path=args.board.replace("\\", "/"), headless=True)
    try:
        result = cli.invoke(session["sessionId"], JS_CAPTURE, timeout_ms=180000)
    finally:
        cli.close_all_opened()

    out = Path(args.out)
    out.parent.mkdir(parents=True, exist_ok=True)
    out.write_text(json.dumps(result, ensure_ascii=False, indent=1), encoding="utf-8")
    print(
        f"{out} ({out.stat().st_size} bytes): "
        f"{len(result.get('pads', []))} pads, {len(result.get('components', []))} components, "
        f"{len(result.get('lines', []))} tracks, {len(result.get('pours', []))} pours, "
        f"{len(result.get('outlines', []))} outline polyline(s)"
    )
    unnamed = [p for p in result.get("pads", []) if not p.get("designator")]
    if unnamed:
        print(f"WARNING: {len(unnamed)} pad(s) have no owning component")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())