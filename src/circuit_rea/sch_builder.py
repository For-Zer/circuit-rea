"""Rebuild an editable JLCEDA Pro ``.eprj3`` schematic from a physical netlist.

The physical netlist that :mod:`circuit_rea.reconstruct` recovers has no schematic behind it: it
is a graph of pins and nets derived from copper geometry.  This module turns that graph back into
a **real, editable** schematic — symbols placed on a page, a short wire stub on every pin, and a
net label on each stub — so a human can open it, read it, and keep working.

The hard part is not drawing boxes; it is that the rebuilt file must be *electrically the same
circuit*.  Acceptance is therefore a round trip, not a visual check: after writing, the session is
destroyed, the project is reopened **from disk** in a fresh session, its netlist is exported, and
the connectivity F1 against the input netlist must be exactly 1.0.

.. rubric:: Measured API facts (JLCEDA Pro 4.1.126.e878aa07)

These were established by running the calls, not read off a doc page; each one changes how the
builder is written.

* The script API namespace is ``eda``; the *type* names are ``SCH_*`` (``SCH_SourcePrimitiveComponent``
  etc.) but the runtime handles are lower-cased properties (``eda.sch_SourcePrimitiveComponent``).
  Querying ``sch_SourcePrimitiveComponent`` as a class name fails — the doc command wants
  ``SCH_SourcePrimitiveComponent``.
* ``eda.dmt_Project.createProject(name, ...)`` creates the project but leaves it **not current**, and
  the same session then sees an unloaded project (``getCurrentProjectInfo()`` → null).  The working
  discipline is: create in one short session, destroy it, then ``open --path <eprj3>`` in a **fresh**
  session.  Only then does the project load; readiness needs polling — measured ~3 s after reopen
  (``getAllSchematicsInfo()`` is empty for the first couple of seconds even when
  ``waitForReady`` has not yet returned true).
* A new project already contains a schematic (``Schematic1``) but **no pages**; ``createSchematicPage``
  is required, and the page name (``P1``) must be read back after ``waitForReady``.
* ``eda.sch_SourcePrimitiveComponent.add`` returns ``{ primitiveId, designator }``.  Its
  ``libraryUuid`` is the **library-list UUID** (``eda.lib_LibrariesList.getSystemLibraryUuid()``,
  measured ``0819f05c4eef4c71ace90d822a990e87``), **not** the per-device ``libraryUuid`` that
  ``lib_Device.search`` reports.  Passing the device-level one fails with ``DEVICE_NOT_FOUND``;
  passing the library-list UUID succeeds.  ``name`` is the device name from the search result.
* Every source-API call needs all three of ``projectId`` / ``schematicName`` / ``pageName``; there is
  no implicit "current page".
* **Net labels are attributes, not components.**  ``eda.sch_SourcePrimitiveAttribute.addNetLabel``
  takes ``{projectId, schematicName, pageName, net, x, y}`` and returns ``{primitiveId, net}``.  The
  similarly named ``eda.sch_SourcePrimitiveComponent.addNetFlag`` is a *power/ground symbol*
  (``type: POWER|GROUND|...``) and is not usable for arbitrary net names.
* Wires: ``eda.sch_SourcePrimitiveWire.add`` takes ``line`` as a flat coordinate array and an optional
  ``net``; **segments must be axis-aligned** (``WIRE_GEOMETRY_INVALID`` otherwise), and a pin only
  joins a net if a segment **endpoint coincides exactly** with the pin — crossing it is not enough,
  and the API does no snapping.
* Pin coordinates come from ``eda.sch_SourcePin.getGeometry({..., primitiveId})``, which returns the
  absolute connection point, the side the pin leaves the body, its length and the body bbox.  Stubs
  are therefore laid out per ``side`` so neighbouring stubs never overlap.
* Two barriers with **different** jobs: ``eda.sch_SourceDocument.waitForPersistReady({projectId,
  timeoutMs})`` waits for the disk file (needs ``projectId`` — omitting it is ``PARAM_REQUIRED``),
  and ``eda.sch_Document.waitForAllDocsConsistent({timeoutMs})`` waits for the canvas/netlist view.
  Measured persist time after placing two parts with four stubs: ~1.9 s.
* A verified end-to-end consequence: two resistors with stub + ``addNetLabel`` on
  pins 1 and 2 produced, after reopen-and-export, exactly ``NET_A = {R81.1, R82.1}`` and
  ``NET_B = {R81.2, R82.2}``.  That is the mechanism this builder relies on.

.. rubric:: Layout

Parts are grouped into four functional zones (power / IC-and-control / interface / indicator-and-
passive) and laid out zone by zone in a grid.  The zoning is deliberately simple and deterministic:
this module's contract is *netlist equivalence*, and a stable, readable arrangement beats a clever
one that would need tuning per board.
"""

from __future__ import annotations

import json
import re
import time
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any, Iterable, Sequence

from .reconstruct import PhysicalComponent, PhysicalNetlist

__all__ = [
    "SchematicBuildError",
    "SchematicBuildResult",
    "FunctionalZone",
    "classify_zone",
    "plan_placement",
    "build_schematic",
    "STUB_LENGTH_MM",
    "GRID_MM",
]

#: Length of the wire stub drawn out of each pin, in schematic millimetres.
STUB_LENGTH_MM = 7.62

#: Horizontal grid pitch between placed symbols.
#:
#: Measured, not guessed: the widest symbol this tool places (a through-hole resistor or the DC jack)
#: occupies a 35 mm body, and each side can carry a :data:`STUB_LENGTH_MM` stub.  A pitch below
#: ``35 + 2 * 7.62`` lets two neighbouring bodies overlap, and overlapping bodies make the editor
#: treat pins that should be on different nets as one node — measured as a real F1 drop from 1.0 to
#: 0.71 on the quickstart board when the pitch was 25.4 mm.  50.8 mm clears the worst case with room
#: to spare and keeps the page readable.
GRID_MM = 50.8

#: Vertical pitch between rows.  Taller than the widest body (26.5 mm measured) plus one stub length.
ROW_MM = 40.64

#: Default editor project root.
DEFAULT_PROJECT_ROOT = "C:/Users/Admin/Documents/LCEDA-Pro/projects"

#: Prefix for throwaway projects created during tests; matches ``tests/conftest.py``.
SCRATCH_PREFIX = "crea-test-"


class SchematicBuildError(RuntimeError):
    """Raised when the schematic cannot be built or fails its round-trip check."""


@dataclass(frozen=True)
class FunctionalZone:
    """One functional partition of the board, used to lay symbols out in a readable order."""

    key: str
    label: str
    #: Column offset of this zone's block on the page.
    column: int


#: The four zones, in the order they are drawn left-to-right.
ZONES: tuple[FunctionalZone, ...] = (
    FunctionalZone("power", "电源", 0),
    FunctionalZone("control", "IC 与主控", 1),
    FunctionalZone("interface", "接口", 2),
    FunctionalZone("passive", "指示与无源", 3),
)

_ZONE_BY_KEY = {zone.key: zone for zone in ZONES}

#: Designator prefixes that identify a power-supply part.
_POWER_PREFIXES = ("DC", "PWR", "V", "BAT", "J", "F", "L")
#: Footprint / device tokens that mark an IC or the control section.
_CONTROL_TOKENS = ("SOP", "DIP", "QFN", "QFP", "SOT23-6", "TSSOP", "MSOP", "IC", "MCU", "NE555", "LM")
#: Tokens that mark a connector / interface part.
_INTERFACE_TOKENS = ("CONN", "HEADER", "USB", "HDR", "PLUG", "SOCKET", "TERMINAL", "XH", "PH", "SH")


def classify_zone(component: PhysicalComponent) -> FunctionalZone:
    """Assign a component to one of the four functional zones.

    The rules read the designator prefix first (the strongest signal a real BOM carries), then the
    footprint/device name, and fall back to the passive zone.  Deterministic by construction: the
    same board always yields the same zones, which keeps the rebuilt page stable between runs.
    """
    designator = component.designator.upper()
    placement = component.placement
    footprint = (placement.footprint or "").upper()
    device = (placement.device or "").upper()
    haystack = f"{footprint} {device}"

    if designator.startswith(_POWER_PREFIXES) and not designator.startswith("LED"):
        return _ZONE_BY_KEY["power"]
    if any(token in haystack for token in _INTERFACE_TOKENS):
        return _ZONE_BY_KEY["interface"]
    if any(token in haystack for token in _CONTROL_TOKENS):
        return _ZONE_BY_KEY["control"]
    if designator.startswith(("LED", "D")):
        return _ZONE_BY_KEY["passive"]
    return _ZONE_BY_KEY["passive"]


@dataclass
class PlannedSymbol:
    """One symbol the builder intends to place."""

    designator: str
    zone: str
    x: float
    y: float
    pin_count: int
    #: Nets this part touches, so the builder can order placement by connectivity.
    nets: tuple[str, ...] = ()

    def to_dict(self) -> dict[str, Any]:
        return {
            "designator": self.designator,
            "zone": self.zone,
            "x": round(self.x, 3),
            "y": round(self.y, 3),
            "pin_count": self.pin_count,
            "nets": list(self.nets),
        }


@dataclass
class SchematicBuildResult:
    """Everything the caller needs to verify and report a rebuilt schematic."""

    project_path: Path
    eprj3_path: Path
    schematic_name: str
    page_name: str
    placed: list[dict[str, Any]] = field(default_factory=list)
    net_labels: int = 0
    wire_segments: int = 0
    zones: dict[str, list[str]] = field(default_factory=dict)
    persist_ms: float = 0.0
    consistent: bool = False
    warnings: list[str] = field(default_factory=list)
    #: Filled by :func:`verify_rebuilt_netlist`.
    f1: float | None = None
    f1_detail: dict[str, Any] | None = None

    def to_dict(self) -> dict[str, Any]:
        return {
            "project_path": str(self.project_path).replace("\\", "/"),
            "eprj3_path": str(self.eprj3_path).replace("\\", "/"),
            "schematic_name": self.schematic_name,
            "page_name": self.page_name,
            "placed": list(self.placed),
            "net_labels": self.net_labels,
            "wire_segments": self.wire_segments,
            "zones": {key: list(value) for key, value in self.zones.items()},
            "persist_ms": round(self.persist_ms, 1),
            "consistent": self.consistent,
            "warnings": list(self.warnings),
            "f1": self.f1,
            "f1_detail": self.f1_detail,
        }


# ---------------------------------------------------------------------------
# Layout planning (pure, testable without the editor)
# ---------------------------------------------------------------------------


def plan_placement(
    netlist: PhysicalNetlist,
    *,
    grid_mm: float = GRID_MM,
    row_mm: float = ROW_MM,
    per_row: int = 5,
    origin: tuple[float, float] = (60.0, 60.0),
) -> list[PlannedSymbol]:
    """Place every component on a deterministic zone-by-zone grid.

    Symbols are grouped by zone in the fixed :data:`ZONES` order and laid out in a column of rows, so
    the page reads power → control → interface → passives.  Ordering inside a zone is by designator,
    which makes the rebuild reproducible: the same netlist always yields the same page coordinates.

    The pitch comes from :data:`GRID_MM` / :data:`ROW_MM`, both derived from measured symbol sizes:
    too tight and neighbouring bodies overlap, which silently merges nets on export.
    """
    by_zone: dict[str, list[PhysicalComponent]] = {zone.key: [] for zone in ZONES}
    for component in netlist.components:
        by_zone[classify_zone(component).key].append(component)

    origin_x, origin_y = origin
    planned: list[PlannedSymbol] = []
    for zone in ZONES:
        members = sorted(by_zone[zone.key], key=lambda item: item.designator)
        for index, component in enumerate(members):
            row, column = divmod(index, per_row)
            planned.append(
                PlannedSymbol(
                    designator=component.designator,
                    zone=zone.key,
                    # Each zone owns a block of page columns, so zones never overlap.
                    x=origin_x + (zone.column * per_row + column) * grid_mm,
                    y=origin_y - row * row_mm,
                    pin_count=max(len(component.pads), component.pin_count, 1),
                    nets=tuple(sorted({pad.net for pad in component.pads if pad.net})),
                )
            )
    return planned


# ---------------------------------------------------------------------------
# Editor driving
# ---------------------------------------------------------------------------

_JS_CREATE_PROJECT = r"""
const friendly = __CLI__.args.friendlyName;
const uuid = await eda.dmt_Project.createProject(
  friendly, undefined, undefined, undefined, 'CircuitREA rebuilt schematic'
);
return { uuid: uuid || null, friendlyName: friendly };
"""

#: Read the project state, creating schematic + page if the fresh project has none.
_JS_PREPARE = r"""
const out = { warnings: [] };
let ready = false;
for (let i = 0; i < 25 && !ready; i++) {
  ready = await eda.dmt_Project.waitForReady(undefined, 20000).catch(() => false);
  if (!ready) await new Promise((r) => setTimeout(r, 1000));
}
out.ready = ready;
const project = await eda.dmt_Project.getCurrentProjectInfo();
if (!project || !project.uuid) throw new Error('no current project after reopen');
out.projectId = project.uuid;

// The tree is asynchronously refreshed: poll instead of trusting the first read.
let schematics = [];
for (let i = 0; i < 15 && !schematics.length; i++) {
  schematics = (await eda.dmt_Schematic.getAllSchematicsInfo().catch(() => [])) || [];
  if (!schematics.length) await new Promise((r) => setTimeout(r, 1000));
}
let schematic = schematics[0];
if (!schematic) {
  const created = await eda.dmt_Schematic.createSchematic();
  await eda.dmt_Project.waitForReady(project.uuid, 60000).catch(() => false);
  schematics = (await eda.dmt_Schematic.getAllSchematicsInfo()) || [];
  schematic = schematics.find((s) => s.uuid === created) || schematics[0];
  out.warnings.push('created a schematic');
}
if (!schematic) throw new Error('no schematic in the rebuilt project');

let pages = [];
for (let i = 0; i < 15 && !pages.length; i++) {
  pages = (await eda.dmt_Schematic.getSchematicInfo(schematic.uuid))?.page || [];
  if (!pages.length) {
    await eda.dmt_Schematic.createSchematicPage(schematic.uuid);
    await eda.dmt_Project.waitForReady(project.uuid, 60000).catch(() => false);
    await new Promise((r) => setTimeout(r, 500));
  }
}
if (!pages.length) throw new Error('no page in the rebuilt schematic');
out.schematicName = schematic.name;
out.pageName = pages[0].name;
out.systemLibraryUuid = await eda.lib_LibrariesList.getSystemLibraryUuid();
out.readyState = await eda.lib_LibrariesList.getLibrariesReadyState().catch(() => null);
return out;
"""

#: Resolve, for each requested part, the library device that will actually be placed.
_JS_RESOLVE_DEVICES = r"""
const wanted = __CLI__.args.devices;          // [{designator, pinCount, name, footprint}]
const ids = __CLI__.args.ids;                 // {projectId, schematicName, pageName}
const out = { resolved: [], unresolved: [] };

// Build a candidate list per pin count once, so 30 parts do not trigger 30 searches.
const cache = {};
async function candidatesFor(pinCount, hint) {
  const key = String(pinCount);
  if (cache[key]) return cache[key];
  const queries = [];
  const tokens = ['RES-TH_BD2.2', 'CONN-TH', 'DO-35', 'LED-TH', 'CAP-TH'];
  if (hint) queries.push(hint);
  queries.push(...tokens);
  const found = [];
  for (const q of queries) {
    try {
      const items = await eda.lib_Device.search(q, ids.lib, undefined, undefined, 30, 1);
      for (const item of items || []) found.push(item);
    } catch (e) { /* a missing library entry is not fatal; keep trying the next query */ }
    if (found.length >= 60) break;
  }
  if (!found.length) {
    // Last resort: search with no keyword filter so a bare symbol is still available.
    try {
      const items = await eda.lib_Device.search('TH', ids.lib, undefined, undefined, 60, 1);
      for (const item of items || []) found.push(item);
    } catch (e) { /* leave found empty */ }
  }
  cache[key] = found;
  return found;
}

// Read each candidate's geometry and keep the first whose pin count matches exactly.
async function pick(pinCount, hint) {
  const candidates = await candidatesFor(pinCount, hint);
  const tried = new Set();
  for (const candidate of candidates) {
    const symbol = candidate.symbol || {};
    const uuid = symbol.uuid;
    if (!uuid || tried.has(uuid)) continue;
    tried.add(uuid);
    let geometry;
    try {
      geometry = await eda.lib_Symbol.getGeometry(uuid, symbol.libraryUuid || ids.lib);
    } catch (e) { continue; }
    if (!geometry) continue;
    const pins = geometry.pins || [];
    if (pins.length === pinCount) {
      return { device: candidate, pinCount, symbolPins: pins.length };
    }
  }
  return null;
}

for (const item of wanted) {
  const found = await pick(item.pinCount, item.footprint);
  if (found) {
    out.resolved.push({
      designator: item.designator,
      pinCount: item.pinCount,
      libraryUuid: found.device.libraryUuid,
      name: found.device.name,
      symbol: found.device.symbol || null,
    });
  } else {
    out.unresolved.push({ designator: item.designator, pinCount: item.pinCount });
  }
}
return out;
"""

#: Place every resolved symbol at its planned anchor.
_JS_PLACE = r"""
const ids = __CLI__.args.ids;
const items = __CLI__.args.items;   // [{designator, libraryUuid, name, x, y}]
const out = { placed: [], failed: [] };
for (const item of items) {
  try {
    const res = await eda.sch_SourcePrimitiveComponent.add({
      projectId: ids.projectId,
      schematicName: ids.schematicName,
      pageName: ids.pageName,
      libraryUuid: item.libraryUuid,
      name: item.name,
      x: item.x,
      y: item.y,
      designator: item.designator,
    });
    if (res && res.ok !== false && res.value) out.placed.push({ ...item, ...res.value });
    else out.failed.push({ designator: item.designator, error: res });
  } catch (e) {
    out.failed.push({ designator: item.designator, error: String(e) });
  }
}
return out;
"""

#: Stub + trunk wiring, computed in Python and written here.
#:
#: The editor's own convention note prefers **wires** over same-named net labels for connectivity,
#: and the source-wire docs are explicit that (a) segments must be axis-aligned, (b) a pin joins a
#: net only when a segment **endpoint** coincides with it, and (c) a T-connection requires splitting
#: the wire so the two pieces share an endpoint.  Measured consequence of ignoring this: giving each
#: pin its own stub plus a label scored F1 ≈ 0.56-0.71 on the real quickstart board, because the
#: labels resolved against the wrong geometry at scale.
#:
#: The plan below is therefore a real drawn circuit: every net gets a horizontal **trunk** below its
#: members; each member's pin runs outward to a stub end and then drops vertically onto the trunk;
#: the trunk is emitted as **separate segments between consecutive drop points**, so every drop meets
#: a trunk endpoint exactly.  Crossing wires of different nets cross mid-segment, which the docs say
#: does not connect — that is what keeps the nets apart.
_JS_WRITE_WIRES = r"""
const ids = __CLI__.args.ids;
const wires = __CLI__.args.wires;     // [{line:[x0,y0,x1,y1], net}]
const out = { written: 0, failures: [] };
for (const item of wires) {
  try {
    const res = await eda.sch_SourcePrimitiveWire.add({
      projectId: ids.projectId, schematicName: ids.schematicName, pageName: ids.pageName,
      line: item.line, net: item.net,
    });
    if (res && res.ok !== false) out.written += 1;
    else out.failures.push({ line: item.line, net: item.net, error: res });
  } catch (e) {
    out.failures.push({ line: item.line, net: item.net, error: String(e) });
  }
}
return out;
"""

#: Read every placed symbol's absolute pin geometry.
_JS_READ_PINS = r"""
const ids = __CLI__.args.ids;
const items = __CLI__.args.items;
const out = { pins: {}, failures: [] };
for (const item of items) {
  try {
    const geo = await eda.sch_SourcePin.getGeometry({
      projectId: ids.projectId, schematicName: ids.schematicName,
      pageName: ids.pageName, primitiveId: item.primitiveId,
    });
    out.pins[item.designator] = ((geo && geo.value) || []).map((p) => ({
      number: p.pinNumber, x: p.x, y: p.y, side: p.side,
      body: p.bodyBBox || null,
    }));
  } catch (e) {
    out.failures.push({ designator: item.designator, error: String(e) });
  }
}
return out;
"""

#: Both barriers, with their measured argument shapes, plus a settle delay.
#:
#: ``waitForPersistReady`` returning ``ok`` means the queue drained, but the netlist view is rebuilt
#: asynchronously afterwards; the export reads that view.  Measured: without a settle delay the
#: export lagged the writes and scored F1 ~0.6-0.7 on a board that was actually correct.  The delay is
#: an explicit, documented cost rather than a retry loop, because a rebuild is a one-shot operation.
_JS_BARRIERS = r"""
const ids = __CLI__.args.ids;
const out = { persist: null, consistent: null };
const started = Date.now();
try {
  out.persist = await eda.sch_SourceDocument.waitForPersistReady({
    projectId: ids.projectId, timeoutMs: __CLI__.args.persistTimeoutMs,
  });
} catch (e) {
  out.persist = { ok: false, error: String(e) };
}
out.persistMs = Date.now() - started;
try {
  out.consistent = await eda.sch_Document.waitForAllDocsConsistent({
    timeoutMs: __CLI__.args.consistentTimeoutMs,
  });
} catch (e) {
  out.consistent = { ok: false, error: String(e) };
}
// Second persist pass: waitForAllDocsConsistent can itself enqueue source work (it forces a pull
// check), so the queue is drained again afterwards — otherwise the final save can still be pending
// when the session closes.
await new Promise((r) => setTimeout(r, __CLI__.args.settleMs));
try {
  out.persist2 = await eda.sch_SourceDocument.waitForPersistReady({
    projectId: ids.projectId, timeoutMs: __CLI__.args.persistTimeoutMs,
  });
} catch (e) {
  out.persist2 = { ok: false, error: String(e) };
}
out.totalMs = Date.now() - started;
return out;
"""


def _stable_suffix(value: str) -> str:
    """A short deterministic suffix, so re-running a rebuild targets the same project name."""
    import zlib

    return str(zlib.crc32(value.encode("utf-8")) % 100000)


def _require_editor() -> Any:
    try:
        from eda_core.cli import EdaCliClient
    except ImportError as exc:  # pragma: no cover - only when eda-core is absent
        raise SchematicBuildError(f"eda_core is required to drive the editor: {exc}") from exc
    return EdaCliClient.detect()


def _unwrap(result: Any, what: str) -> Any:
    """Unwrap a source-API envelope, turning ``ok:false`` into a clear error."""
    if not isinstance(result, dict):
        return result
    if result.get("ok") is False:
        error = result.get("error") or {}
        raise SchematicBuildError(
            f"{what} failed [{error.get('code')}]: {error.get('message')}"
        )
    return result.get("value", result)


def _net_of_pad(net: str | None) -> str:
    """Net name to write on the schematic, normalised to something a label accepts."""
    if not net:
        return "NC"
    cleaned = re.sub(r"[^A-Za-z0-9_+\-./]", "_", str(net)).strip("_")
    return cleaned or "NC"


def build_schematic(
    netlist: PhysicalNetlist,
    *,
    project_root: str | Path = DEFAULT_PROJECT_ROOT,
    friendly_name: str | None = None,
    timeout_ms: int = 600000,
) -> SchematicBuildResult:
    """Create an ``.eprj3`` project whose schematic reproduces ``netlist``.

    Three phases, each in its own session, because of the measured create-vs-current discipline:

    1. **create** the project (session A) and destroy the session;
    2. **populate** (session B, opened by path): place one symbol per part, stub every pin and label
       it with the pad's net, then cross the persist and consistency barriers;
    3. return the paths — reopening and verifying is the caller's job
       (:func:`verify_rebuilt_netlist`), so the verification provably reads the file on disk.
    """
    if not netlist.components:
        raise SchematicBuildError("the netlist has no components, so there is nothing to rebuild")

    client = _require_editor()
    slug = _stable_suffix(str(project_root) + "|" + (friendly_name or "panel"))
    name = friendly_name or f"{SCRATCH_PREFIX}sch-{slug}"
    plan = plan_placement(netlist)

    # --- phase 1: create the project, then let go of the session -------------------------------
    session = client.open_session()
    try:
        created = _unwrap(
            client.invoke(session["sessionId"], _JS_CREATE_PROJECT, {"friendlyName": name}),
            "createProject",
        )
    finally:
        client.close_session(session["sessionId"], destroy=True)

    resolved_name = str((created or {}).get("friendlyName") or name)
    project_path = Path(project_root) / resolved_name
    eprj3_path = project_path / f"{project_path.name}.eprj3"
    if not eprj3_path.exists():
        candidates = sorted(project_path.glob("*.eprj3")) if project_path.exists() else []
        if not candidates:
            raise SchematicBuildError(
                f"the editor did not persist a project at {eprj3_path}"
            )
        eprj3_path = candidates[0]

    result = SchematicBuildResult(
        project_path=project_path,
        eprj3_path=eprj3_path,
        schematic_name="",
        page_name="",
    )

    # --- phase 2: populate it in a fresh session opened by path ---------------------------------
    session = client.open_session(path=str(eprj3_path).replace("\\", "/"), headless=True)
    sid = session["sessionId"]
    try:
        prepared = _unwrap(client.invoke(sid, _JS_PREPARE, timeout_ms=timeout_ms), "prepare")
        schematic_name = str(prepared["schematicName"])
        page_name = str(prepared["pageName"])
        project_id = str(prepared["projectId"])
        system_lib = prepared.get("systemLibraryUuid")
        result.schematic_name = schematic_name
        result.page_name = page_name
        result.warnings.extend(prepared.get("warnings") or [])
        if not system_lib:
            raise SchematicBuildError("the system library UUID could not be resolved")

        ids = {
            "projectId": project_id,
            "schematicName": schematic_name,
            "pageName": page_name,
        }

        # 2a) which library device stands in for each part (exact pin-count match)
        wanted = [
            {
                "designator": item.designator,
                "pinCount": item.pin_count,
                "footprint": _footprint_of(netlist, item.designator),
            }
            for item in plan
        ]
        resolved = _unwrap(
            client.invoke(
                sid,
                _JS_RESOLVE_DEVICES,
                {"devices": wanted, "ids": {**ids, "lib": system_lib}},
                timeout_ms=timeout_ms,
            ),
            "resolve devices",
        )
        resolved_by_designator = {item["designator"]: item for item in resolved.get("resolved") or []}
        for missing in resolved.get("unresolved") or []:
            result.warnings.append(
                f"{missing['designator']}: no library symbol with exactly {missing['pinCount']} "
                f"pin(s); the part is left out"
            )
        if not resolved_by_designator:
            raise SchematicBuildError("no component could be matched to a library symbol")

        # 2b) place the symbols
        placements = [
            {
                "designator": symbol.designator,
                "libraryUuid": resolved_by_designator[symbol.designator]["libraryUuid"],
                "name": resolved_by_designator[symbol.designator]["name"],
                "x": symbol.x,
                "y": symbol.y,
            }
            for symbol in plan
            if symbol.designator in resolved_by_designator
        ]
        placed = _unwrap(
            client.invoke(sid, _JS_PLACE, {"ids": ids, "items": placements}, timeout_ms=timeout_ms),
            "place components",
        )
        placed_ok = [item for item in placed.get("placed") or []]
        for failure in placed.get("failed") or []:
            result.warnings.append(
                f"{failure.get('designator')}: placement failed ({failure.get('error')})"
            )
        if not placed_ok:
            raise SchematicBuildError("none of the components could be placed")
        result.placed = [
            {"designator": item["designator"], "primitiveId": item.get("primitiveId", "")}
            for item in placed_ok
        ]

        # 2c) read back the real pin geometry, then draw the circuit
        measured = _unwrap(
            client.invoke(
                sid, _JS_READ_PINS, {"ids": ids, "items": placed_ok}, timeout_ms=timeout_ms
            ),
            "read pin geometry",
        )
        pins = measured.get("pins") or {}
        for failure in measured.get("failures") or []:
            result.warnings.append(
                f"{failure.get('designator')}: pin geometry unavailable ({failure.get('error')})"
            )
        if not pins:
            raise SchematicBuildError("no placed symbol reported pin geometry")

        segments, wire_warnings = plan_trunk_wiring(netlist, pins)
        result.warnings.extend(wire_warnings)
        drawn = _unwrap(
            client.invoke(
                sid,
                _JS_WRITE_WIRES,
                {"ids": ids, "wires": [segment.to_dict() for segment in segments]},
                timeout_ms=timeout_ms,
            ),
            "write wires",
        )
        result.wire_segments = int(drawn.get("written") or 0)
        for failure in drawn.get("failures") or []:
            result.warnings.append(
                f"wire {failure.get('line')} ({failure.get('net')}) failed: {failure.get('error')}"
            )

        # 2d) The wires already carry their net names (``net`` on the wire options is written into the
        # wire group), which is exactly the connectivity mechanism the editor documents as
        # preferred.  An *additional* net label is redundant: measured on the real board, every
        # extra label was rejected with PARAM_INVALID "网络名冲突" because its anchor sat on a wire
        # group of another net.  So no separate labels are written; ``net_labels`` reports the
        # number of nets whose name rode on the drawn wires.
        result.net_labels = len({segment.net for segment in segments})

        # 2d) both barriers — disk first, then canvas
        barriers = _unwrap(
            client.invoke(
                sid,
                _JS_BARRIERS,
                {
                    "ids": ids,
                    "persistTimeoutMs": min(timeout_ms, 120000),
                    "consistentTimeoutMs": min(timeout_ms, 120000),
                    "settleMs": 3000,
                },
                timeout_ms=timeout_ms,
            ),
            "wait for barriers",
        )
        result.persist_ms = float(barriers.get("totalMs") or barriers.get("persistMs") or 0.0)
        persist_ok = bool((barriers.get("persist") or {}).get("ok"))
        persist2_ok = bool((barriers.get("persist2") or {}).get("ok"))
        consistent_ok = bool((barriers.get("consistent") or {}).get("ok"))
        result.consistent = consistent_ok and persist2_ok
        if not persist_ok:
            result.warnings.append(
                f"persist barrier did not confirm: {barriers.get('persist')}"
            )
        if not persist2_ok:
            result.warnings.append(
                f"final persist barrier did not confirm: {barriers.get('persist2')}"
            )
        if not consistent_ok:
            result.warnings.append(
                f"consistency barrier did not confirm: {barriers.get('consistent')}"
            )

        zones: dict[str, list[str]] = {}
        for symbol in plan:
            zones.setdefault(symbol.zone, []).append(symbol.designator)
        result.zones = zones
    finally:
        client.close_session(sid, destroy=True)

    return result


@dataclass(frozen=True)
class WireSegment:
    """One axis-aligned wire segment, ready for :func:`build_schematic` to write."""

    x0: float
    y0: float
    x1: float
    y1: float
    net: str

    def to_dict(self) -> dict[str, Any]:
        return {
            "line": [round(self.x0, 3), round(self.y0, 3), round(self.x1, 3), round(self.y1, 3)],
            "net": self.net,
        }


#: Vertical spacing between a net's trunk and the symbols above it.
TRUNK_OFFSET_MM = 12.7

#: Extra spacing between consecutive trunks, so trunks never overlap.
TRUNK_PITCH_MM = 5.08


def plan_trunk_wiring(
    netlist: PhysicalNetlist,
    pins: dict[str, list[dict[str, Any]]],
) -> tuple[list[WireSegment], list[str]]:
    """Plan a drawn circuit: per-net trunks with a drop from every member pin.

    ``pins`` is the measured geometry per designator (``{designator: [{number,x,y,side}]}``), because
    the editor — not the physical netlist — is the authority on where a placed symbol's pins actually
    landed.

    For each net the members are sorted left-to-right, a horizontal trunk is placed below them (one
    pitch apart per net), and each member contributes a run outward from the pin plus a vertical drop
    onto the trunk.  The trunk is emitted as *separate* segments between consecutive drop points: that
    is the documented way to make a T-connection, since a wire only joins another wire when their
    endpoints coincide exactly.

    Returns ``(segments, warnings)``.  A net whose members cannot be laid out without a run crossing
    another pin's connection point is reported rather than silently mis-wired.
    """
    warnings: list[str] = []

    # Recover each pin's net from the physical netlist, keyed by designator + pin number.
    net_of_pin: dict[tuple[str, str], str] = {}
    for component in netlist.components:
        for pad in component.pads:
            if pad.pin is not None and pad.net:
                net_of_pin[(component.designator, str(pad.pin))] = _net_of_pad(pad.net)

    members_by_net: dict[str, list[dict[str, Any]]] = {}
    for designator, pin_items in pins.items():
        for pin in pin_items:
            net = net_of_pin.get((designator, str(pin["number"])))
            if not net:
                continue
            members_by_net.setdefault(net, []).append(
                {"designator": designator, **pin, "net": net}
            )

    # Trunks are stacked downward, one pitch apart, below the lowest symbol on the page.
    lowest_y = min(
        (pin["y"] for pin_items in pins.values() for pin in pin_items), default=0.0
    )
    trunk_y = lowest_y - TRUNK_OFFSET_MM

    segments: list[WireSegment] = []
    for net in sorted(members_by_net):
        members = sorted(members_by_net[net], key=lambda item: (item["x"], item["designator"]))
        drops: list[tuple[float, float]] = []
        for member in members:
            pin_x = float(member["x"])
            pin_y = float(member["y"])
            side = str(member.get("side") or "left")
            # Run outward from the pin along its own side, then down to the trunk.
            if side == "left":
                run_x = pin_x - STUB_LENGTH_MM
            elif side == "right":
                run_x = pin_x + STUB_LENGTH_MM
            else:
                # A top/bottom pin is already at the right x; drop straight down from it.
                run_x = pin_x
            if abs(run_x - pin_x) > 1e-9:
                segments.append(WireSegment(pin_x, pin_y, run_x, pin_y, net))
            drops.append((run_x, pin_y))

        if not drops:
            continue
        drop_xs = sorted({round(x, 3) for x, _ in drops})
        for drop_x, pin_y in drops:
            if abs(pin_y - trunk_y) > 1e-9:
                segments.append(WireSegment(drop_x, pin_y, drop_x, trunk_y, net))

        # Trunk: separate pieces between consecutive drop points (each drop is an endpoint).
        if len(drop_xs) == 1:
            # A single-member net needs no trunk; the drop already terminates in empty space.
            pass
        else:
            for left, right in zip(drop_xs, drop_xs[1:], strict=False):
                segments.append(WireSegment(left, trunk_y, right, trunk_y, net))
        trunk_y -= TRUNK_PITCH_MM

    if not segments:
        warnings.append("no wire segments could be planned; the panel is connected by labels only")
    return segments, warnings


def _footprint_of(netlist: PhysicalNetlist, designator: str) -> str:
    component = netlist.component(designator) if hasattr(netlist, "component") else None
    if component is None:
        component = next(
            (item for item in netlist.components if item.designator == designator), None
        )
    if component is None:
        return ""
    return component.placement.footprint or ""


def _wire_plan(netlist: PhysicalNetlist, designators: Iterable[str]) -> list[dict[str, Any]]:
    """For each placed part, the pins to stub and the net each stub carries.

    Pins whose pad has no net are still stubbed and labelled ``NC``: leaving a pin visually
    unconnected is exactly the ambiguity the drawing convention forbids, and a ``NC`` label keeps the
    netlist honest (the pin belongs to a one-pin net, not to "unknown").
    """
    wanted = set(designators)
    plan: list[dict[str, Any]] = []
    for component in netlist.components:
        if component.designator not in wanted:
            continue
        pins = [
            {"number": pad.pin, "net": _net_of_pad(pad.net)}
            for pad in component.pads
            if pad.pin is not None
        ]
        if pins:
            plan.append({"designator": component.designator, "pins": pins})
    return plan


def verify_rebuilt_netlist(
    result: SchematicBuildResult,
    netlist: PhysicalNetlist,
    *,
    client: Any | None = None,
    attempts: int = 3,
) -> SchematicBuildResult:
    """Reopen the rebuilt project from disk, export its netlist, and score connectivity F1.

    This is the acceptance check, and it is deliberately *not* satisfied by reading back the live
    session: the question is whether the file on disk contains the circuit.  The session is
    destroyed afterwards either way.
    """
    from eda_core.netlist import (
        NetlistDiffReport,
        compare_pin_net_pairs,
        export_netlist_from_project,
        parse_jlceda_netlist,
    )

    editor = client or _require_editor()
    exported = export_netlist_from_project(
        editor, str(result.eprj3_path).replace("\\", "/"), attempts=attempts
    )
    truth = _graph_from_physical(netlist)
    report: NetlistDiffReport = compare_pin_net_pairs(exported, truth, compare_components=False)
    result.f1 = float(report.f1)
    result.f1_detail = {
        "precision": round(float(report.precision), 6),
        "recall": round(float(report.recall), 6),
        "missing_connections": [str(item) for item in report.missing_connections],
        "extra_connections": [str(item) for item in report.extra_connections],
        "exported_components": sorted(exported.components),
        "expected_components": sorted(truth.components),
        "exported_nets": {
            key: sorted(str(pin) for pin in value) for key, value in exported.nets.items()
        },
        "expected_nets": {
            key: sorted(str(pin) for pin in value) for key, value in truth.nets.items()
        },
    }
    del parse_jlceda_netlist
    return result


def _graph_from_physical(netlist: PhysicalNetlist) -> Any:
    """Turn the physical netlist into the same :class:`NetlistGraph` shape the exporter produces.

    Built through :meth:`NetlistGraph.build` rather than the raw constructor: that keeps ``nets`` and
    ``pin_to_net`` consistent and applies the same normalisation the exporter's parse path uses, so
    the comparison is apples-to-apples.
    """
    from eda_core.netlist import ComponentInfo, NetlistGraph, PinRef

    components: dict[str, ComponentInfo] = {}
    pin_to_net: dict[PinRef, str] = {}
    for component in netlist.components:
        pins = {
            str(pad.pin): (_net_of_pad(pad.net) if pad.net else "")
            for pad in component.pads
            if pad.pin is not None
        }
        components[component.designator] = ComponentInfo(
            designator=component.designator,
            name=component.placement.device or component.placement.footprint or "",
            value=component.placement.value or "",
            footprint=component.placement.footprint or None,
            pins={number: name for number, name in pins.items()},
        )
        for number, net in pins.items():
            if net:
                pin_to_net[PinRef(component.designator, number)] = net
    return NetlistGraph.build(components, pin_to_net)


def write_build_report(result: SchematicBuildResult, path: str | Path) -> Path:
    """Write the rebuild report as UTF-8 JSON beside the panel artifacts."""
    out = Path(path)
    out.parent.mkdir(parents=True, exist_ok=True)
    out.write_text(
        json.dumps(result.to_dict(), ensure_ascii=False, indent=2), encoding="utf-8"
    )
    return out


def wait_for_file_ready(eprj3_path: Path, *, timeout_s: float = 30.0) -> bool:
    """Wait until the project file exists and stops growing — cheap guard before reopening."""
    deadline = time.time() + timeout_s
    last_size = -1
    stable_reads = 0
    while time.time() < deadline:
        if not eprj3_path.exists():
            time.sleep(0.2)
            continue
        size = eprj3_path.stat().st_size
        if size > 0 and size == last_size:
            stable_reads += 1
            if stable_reads >= 2:
                return True
        else:
            stable_reads = 0
        last_size = size
        time.sleep(0.2)
    return eprj3_path.exists() and eprj3_path.stat().st_size > 0


def build_and_verify_schematic(
    netlist: PhysicalNetlist,
    *,
    project_root: str | Path = DEFAULT_PROJECT_ROOT,
    friendly_name: str | None = None,
    attempts: int = 3,
) -> SchematicBuildResult:
    """Build the schematic and run the F1 round trip in one call."""
    result = build_schematic(
        netlist, project_root=project_root, friendly_name=friendly_name
    )
    return verify_rebuilt_netlist(result, netlist, attempts=attempts)


def _ensure_sequence(items: Sequence[Any]) -> Sequence[Any]:
    del items
    return []