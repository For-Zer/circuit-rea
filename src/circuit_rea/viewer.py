"""Self-contained interactive HTML viewer for a reconstructed board.

The page is a single ``.html`` file with the board data and the rendering code inlined, so
it opens by double-click from a USB stick, works offline, and needs no server.  What it
shows is the point of the whole pipeline: **click any pad and the entire physical net
highlights**, with every component pin on that net listed beside it.

Rendering is plain SVG built from the Shapely geometry that was already computed for the
report, so the picture cannot drift from the numbers.  Top and bottom copper are separate
layers with independent visibility toggles, which is what makes a two-layer board readable.
"""

from __future__ import annotations

import html
import json
from dataclasses import dataclass
from pathlib import Path
from typing import Any, Iterable, Mapping, Sequence

from shapely.geometry.base import BaseGeometry

from .reconstruct import PhysicalNetlist

__all__ = ["ViewerData", "build_viewer_data", "render_viewer_html", "write_viewer"]

#: Cap on drawn copper pieces, so a huge board cannot produce an unusable page.
MAX_GEOMETRY_ITEMS = 4000


@dataclass
class ViewerData:
    """Everything the page needs, already reduced to primitives."""

    title: str
    width_mm: float
    height_mm: float
    origin_x: float
    origin_y: float
    outline: str | None
    pads: list[dict[str, Any]]
    nets: dict[str, dict[str, Any]]
    copper: dict[str, list[str]]
    components: list[dict[str, Any]]
    warnings: list[str]
    stats: dict[str, Any]

    def to_dict(self) -> dict[str, Any]:
        return {
            "title": self.title,
            "width_mm": self.width_mm,
            "height_mm": self.height_mm,
            "origin_x": self.origin_x,
            "origin_y": self.origin_y,
            "outline": self.outline,
            "pads": self.pads,
            "nets": self.nets,
            "copper": self.copper,
            "components": self.components,
            "warnings": self.warnings,
            "stats": self.stats,
        }


def _svg_path(geometry: BaseGeometry, *, scale: float = 1000.0) -> str:
    """Convert a polygon/multipolygon to an SVG path string in **board millimetres**.

    Coordinates are multiplied by ``scale`` and rounded to integers so the path stays small;
    the SVG applies the offset and the Y flip once, via a group transform, so every shape
    here stays in plain board coordinates (``x * scale``, ``y * scale`` with Y up).
    """
    if geometry is None or geometry.is_empty:
        return ""

    def ring_path(coords: Iterable[Sequence[float]]) -> str:
        points = list(coords)
        if not points:
            return ""
        head = f"M{round(points[0][0] * scale)} {round(points[0][1] * scale)}"
        body = " ".join(f"L{round(x * scale)} {round(y * scale)}" for x, y in points[1:])
        return f"{head}{body}Z"

    parts: list[str] = []
    if geometry.geom_type == "Polygon":
        polygons = [geometry]
    elif geometry.geom_type == "MultiPolygon":
        polygons = list(geometry.geoms)
    else:
        polygons = []
    for polygon in polygons:
        if polygon.is_empty:
            continue
        exterior = ring_path(polygon.exterior.coords)
        if not exterior:
            continue
        holes = " ".join(ring_path(interior.coords) for interior in polygon.interiors)
        parts.append(exterior + holes)
    return " ".join(parts)


def build_viewer_data(
    netlist: PhysicalNetlist,
    *,
    title: str = "CircuitREA",
    outline: BaseGeometry | None = None,
    copper: Mapping[str, Iterable[BaseGeometry]] | None = None,
) -> ViewerData:
    """Reduce a netlist (and optional copper geometry) to JSON-safe viewer primitives."""
    xs: list[float] = []
    ys: list[float] = []
    for pad in netlist.pads:
        xs.append(pad.x)
        ys.append(pad.y)
    if outline is not None and not outline.is_empty:
        minx, miny, maxx, maxy = outline.bounds
        xs.extend([minx, maxx])
        ys.extend([miny, maxy])
    if not xs or not ys:
        minx, miny, maxx, maxy = 0.0, 0.0, 10.0, 10.0
    else:
        minx, miny, maxx, maxy = min(xs), min(ys), max(xs), max(ys)
    padding = 2.0
    origin_x = minx - padding
    origin_y = miny - padding
    width = max(maxx - minx + 2 * padding, 1.0)
    height = max(maxy - miny + 2 * padding, 1.0)

    # Net membership, computed from pads so the page and the report share one source.
    net_members: dict[str, list[dict[str, Any]]] = {}
    for pad in netlist.pads:
        if not pad.net:
            continue
        net_members.setdefault(pad.net, []).append(
            {
                "designator": pad.designator,
                "pin": pad.pin,
                "x": round(pad.x, 4),
                "y": round(pad.y, 4),
                "side": pad.side,
            }
        )

    nets: dict[str, dict[str, Any]] = {}
    for name, members in net_members.items():
        unique_pins = sorted(
            {f"{member['designator']}.{member['pin']}" for member in members if member["designator"]}
        )
        nets[name] = {
            "pin_count": len(unique_pins),
            "pins": unique_pins,
            "members": members,
        }

    copper_paths: dict[str, list[str]] = {}
    for layer_name, geometries in (copper or {}).items():
        paths = []
        for geometry in list(geometries)[:MAX_GEOMETRY_ITEMS]:
            path = _svg_path(geometry)
            if path:
                paths.append(path)
        copper_paths[layer_name] = paths

    components = [
        {
            "designator": component.designator,
            "pin_count": component.pin_count,
            "pads": [
                {"pin": pad.pin, "x": round(pad.x, 4), "y": round(pad.y, 4), "net": pad.net}
                for pad in component.pads
            ],
        }
        for component in netlist.components
    ]

    stats = {
        "components": len(netlist.components),
        "pads": len(netlist.pads),
        "nets": len(nets),
        "multi_pad_nets": sum(1 for info in nets.values() if info["pin_count"] >= 2),
        "origin": netlist.origin,
    }
    return ViewerData(
        title=title,
        width_mm=width,
        height_mm=height,
        origin_x=origin_x,
        origin_y=origin_y,
        outline=_svg_path(outline) if outline is not None else None,
        pads=[
            {
                "designator": pad.designator,
                "pin": pad.pin,
                "net": pad.net,
                "x": round(pad.x, 4),
                "y": round(pad.y, 4),
                "side": pad.side,
                "area": round(pad.area_mm2, 4),
            }
            for pad in netlist.pads
        ],
        nets=nets,
        copper=copper_paths,
        components=components,
        warnings=list(netlist.warnings),
        stats=stats,
    )


_HTML_TEMPLATE = """<!DOCTYPE html>
<html lang="zh-CN">
<head>
<meta charset="utf-8">
<meta name="viewport" content="width=device-width, initial-scale=1">
<title>__TITLE__ — CircuitREA 物理网络查看器</title>
<style>
  :root {
    --bg: #0d1117; --panel: #161b22; --border: #30363d; --text: #e6edf3;
    --muted: #8b949e; --accent: #58a6ff; --hl: #ffa657; --top: #1f6feb; --bottom: #8957e5;
  }
  * { box-sizing: border-box; }
  body { margin: 0; background: var(--bg); color: var(--text);
         font: 14px/1.5 "Microsoft YaHei", "Segoe UI", system-ui, sans-serif; }
  header { padding: 14px 20px; border-bottom: 1px solid var(--border); background: var(--panel); }
  header h1 { margin: 0 0 4px; font-size: 17px; }
  header .meta { color: var(--muted); font-size: 12px; }
  .layout { display: flex; height: calc(100vh - 74px); }
  #stage { flex: 1; position: relative; overflow: hidden; cursor: grab; }
  #stage.dragging { cursor: grabbing; }
  svg { width: 100%; height: 100%; display: block; }
  aside { width: 340px; border-left: 1px solid var(--border); background: var(--panel);
          overflow-y: auto; padding: 14px; }
  h2 { font-size: 13px; text-transform: uppercase; letter-spacing: .06em;
       color: var(--muted); margin: 0 0 8px; }
  .row { display: flex; gap: 6px; flex-wrap: wrap; margin-bottom: 10px; }
  button { background: #21262d; color: var(--text); border: 1px solid var(--border);
           border-radius: 6px; padding: 5px 10px; font: inherit; font-size: 12px;
           cursor: pointer; }
  button:hover { border-color: var(--accent); }
  button.on { background: var(--accent); color: #06101f; border-color: var(--accent);
              font-weight: 600; }
  #netlist { display: flex; flex-direction: column; gap: 3px; }
  .net { padding: 5px 8px; border-radius: 5px; border: 1px solid transparent;
         cursor: pointer; font-size: 12.5px; display: flex; justify-content: space-between; }
  .net:hover { background: #21262d; }
  .net.on { background: #2d333b; border-color: var(--hl); }
  .net .count { color: var(--muted); }
  #detail { margin-top: 14px; padding-top: 12px; border-top: 1px solid var(--border); }
  #detail .pin { font-family: ui-monospace, Consolas, monospace; font-size: 12px;
                 padding: 2px 0; }
  .pad { fill: #3fb950; stroke: #0d1117; stroke-width: 1; cursor: pointer; }
  .pad:hover { fill: #fff; }
  .pad.selected { fill: var(--hl); stroke: #fff; stroke-width: 1.6; }
  .pad.dim { fill: #30363d; }
  .pad-net { fill: var(--hl); opacity: .55; pointer-events: none; }
  .copper { fill: none; pointer-events: none; }
  .copper.top { fill: #1f6feb; fill-opacity: .28; stroke: #1f6feb; stroke-width: 30; }
  .copper.bottom { fill: #8957e5; fill-opacity: .24; stroke: #8957e5; stroke-width: 30; }
  .outline { fill: none; stroke: #f0883e; stroke-width: 90; }
  .hint { color: var(--muted); font-size: 12px; margin-top: 8px; }
  #empty { color: var(--muted); font-size: 12px; }
</style>
</head>
<body>
<header>
  <h1>__TITLE__</h1>
  <div class="meta">__META__</div>
</header>
<div class="layout">
  <div id="stage">
    <svg id="svg" viewBox="__VBX__ __VBY__ __VBW__ __VBH__" preserveAspectRatio="xMidYMid meet">
      <!-- Path data is in board millimetres * SCALE with Y up; this group flips Y once so
           the board is drawn as seen from the top, and the viewBox is chosen to match. -->
      <g id="world" transform="scale(1,-1)">
        <g id="copper-top"></g>
        <g id="copper-bottom"></g>
        <g id="outline"></g>
        <g id="pads"></g>
        <g id="links"></g>
      </g>
    </svg>
  </div>
  <aside>
    <h2>图层</h2>
    <div class="row">
      <button id="tgl-top" class="on">顶层铜</button>
      <button id="tgl-bottom" class="on">底层铜</button>
      <button id="tgl-pads" class="on">焊盘</button>
      <button id="reset">重置</button>
    </div>
    <h2>物理网络 <span id="net-count"></span></h2>
    <div id="netlist"></div>
    <div id="detail"><div class="hint">点击任意焊盘或左侧网络，高亮整条物理网络并列出其连接的所有器件引脚。</div></div>
    <h2 style="margin-top:16px">告警</h2>
    <div id="warn" class="hint"></div>
  </aside>
</div>
<script>
const DATA = __DATA__;
const SCALE = 1000;  // svg path units are mm * SCALE
const svg = document.getElementById('svg');
const gTop = document.getElementById('copper-top');
const gBottom = document.getElementById('copper-bottom');
const gOutline = document.getElementById('outline');
const gPads = document.getElementById('pads');
const gLinks = document.getElementById('links');
const netList = document.getElementById('netlist');
const detail = document.getElementById('detail');
const padEls = new Map();
let selected = null;

// The world group applies scale(1,-1), so every drawn coordinate is the board value in
// path units: positive Y is up on screen.  Nothing below needs to flip Y itself.
function makePath(d, cls) {
  const el = document.createElementNS('http://www.w3.org/2000/svg', 'path');
  el.setAttribute('d', d);
  el.setAttribute('class', cls);
  return el;
}

function draw() {
  if (DATA.outline) gOutline.appendChild(makePath(DATA.outline, 'outline'));
  for (const d of (DATA.copper.TOP || [])) gTop.appendChild(makePath(d, 'copper top'));
  for (const d of (DATA.copper.BOTTOM || [])) gBottom.appendChild(makePath(d, 'copper bottom'));

  for (const pad of DATA.pads) {
    const el = document.createElementNS('http://www.w3.org/2000/svg', 'circle');
    el.setAttribute('cx', pad.x * SCALE);
    el.setAttribute('cy', pad.y * SCALE);
    el.setAttribute('r', Math.max(60, Math.min(260, Math.sqrt(Math.max(pad.area, 0.05)) * SCALE / 2)));
    el.setAttribute('class', 'pad');
    el.dataset.net = pad.net || '';
    el.dataset.key = (pad.designator || '') + '.' + (pad.pin || '');
    el.addEventListener('click', (ev) => { ev.stopPropagation(); selectPad(el); });
    gPads.appendChild(el);
    padEls.set(el.dataset.key, el);
  }

  const names = Object.keys(DATA.nets).sort((a, b) =>
    DATA.nets[b].pin_count - DATA.nets[a].pin_count || a.localeCompare(b));
  document.getElementById('net-count').textContent = '(' + names.length + ')';
  for (const name of names) {
    const info = DATA.nets[name];
    const row = document.createElement('div');
    row.className = 'net';
    row.dataset.net = name;
    row.innerHTML = '<span>' + name + '</span><span class="count">' + info.pin_count + ' 引脚</span>';
    row.addEventListener('click', () => selectNet(name));
    netList.appendChild(row);
  }
  const warn = document.getElementById('warn');
  warn.textContent = (DATA.warnings && DATA.warnings.length) ? DATA.warnings.join('；') : '无';
}

function clearHighlight() {
  for (const el of padEls.values()) el.classList.remove('selected', 'dim');
  for (const el of document.querySelectorAll('.net')) el.classList.remove('on');
  gLinks.replaceChildren();
  detail.innerHTML = '<div class="hint">点击任意焊盘或左侧网络，高亮整条物理网络并列出其连接的所有器件引脚。</div>';
  selected = null;
}

function highlightNet(net) {
  clearHighlight();
  if (!net) return;
  selected = net;
  const info = DATA.nets[net];
  const members = info ? info.members : [];
  for (const el of padEls.values()) {
    if (el.dataset.net === net) el.classList.add('selected');
    else el.classList.add('dim');
  }
  // Connect the net's pads in a chain so its physical extent is visible at a glance.
  for (let i = 1; i < members.length; i++) {
    const a = members[i - 1], b = members[i];
    const line = document.createElementNS('http://www.w3.org/2000/svg', 'line');
    line.setAttribute('x1', a.x * SCALE); line.setAttribute('y1', a.y * SCALE);
    line.setAttribute('x2', b.x * SCALE); line.setAttribute('y2', b.y * SCALE);
    line.setAttribute('class', 'pad-net');
    gLinks.appendChild(line);
  }
  for (const el of document.querySelectorAll('.net')) {
    if (el.dataset.net === net) el.classList.add('on');
  }
  const pins = (info && info.pins) || [];
  detail.innerHTML = '<h2>网络 ' + net + '</h2>' +
    '<div class="hint">' + pins.length + ' 个引脚</div>' +
    pins.map(p => '<div class="pin">' + p + '</div>').join('');
}

function selectPad(el) {
  highlightNet(el.dataset.net, el.dataset.key);
}
function selectNet(net) { highlightNet(net, null); }

document.getElementById('tgl-top').onclick = (e) => {
  e.target.classList.toggle('on');
  gTop.style.display = e.target.classList.contains('on') ? '' : 'none';
};
document.getElementById('tgl-bottom').onclick = (e) => {
  e.target.classList.toggle('on');
  gBottom.style.display = e.target.classList.contains('on') ? '' : 'none';
};
document.getElementById('tgl-pads').onclick = (e) => {
  e.target.classList.toggle('on');
  gPads.style.display = e.target.classList.contains('on') ? '' : 'none';
};
document.getElementById('reset').onclick = () => {
  clearHighlight();
  for (const id of ['tgl-top', 'tgl-bottom', 'tgl-pads']) {
    document.getElementById(id).classList.add('on');
  }
  gTop.style.display = ''; gBottom.style.display = ''; gPads.style.display = '';
};
svg.addEventListener('click', clearHighlight);

// Pan/zoom: wheel zooms around the cursor, drag pans.  Pure viewBox math, no dependencies.
let vb = null;
function currentViewBox() {
  if (!vb) {
    const parts = svg.getAttribute('viewBox').split(' ').map(Number);
    vb = { x: parts[0], y: parts[1], w: parts[2], h: parts[3] };
  }
  return vb;
}
function applyViewBox() {
  const v = currentViewBox();
  svg.setAttribute('viewBox', [v.x, v.y, v.w, v.h].join(' '));
}
svg.addEventListener('wheel', (ev) => {
  ev.preventDefault();
  const v = currentViewBox();
  const rect = svg.getBoundingClientRect();
  const fx = (ev.clientX - rect.left) / rect.width;
  const fy = (ev.clientY - rect.top) / rect.height;
  const factor = ev.deltaY < 0 ? 1.15 : 1 / 1.15;
  const nw = v.w * factor, nh = v.h * factor;
  v.x += (v.w - nw) * fx; v.y += (v.h - nh) * fy;
  v.w = nw; v.h = nh;
  applyViewBox();
}, { passive: false });

let drag = null;
svg.addEventListener('mousedown', (ev) => {
  drag = { x: ev.clientX, y: ev.clientY, vb: { ...currentViewBox() } };
  document.getElementById('stage').classList.add('dragging');
});
window.addEventListener('mousemove', (ev) => {
  if (!drag) return;
  const rect = svg.getBoundingClientRect();
  const v = currentViewBox();
  v.x = drag.vb.x - (ev.clientX - drag.x) * drag.vb.w / rect.width;
  v.y = drag.vb.y - (ev.clientY - drag.y) * drag.vb.h / rect.height;
  applyViewBox();
});
window.addEventListener('mouseup', () => {
  drag = null;
  document.getElementById('stage').classList.remove('dragging');
});

draw();
</script>
</body>
</html>
"""


def render_viewer_html(data: ViewerData) -> str:
    """Render :class:`ViewerData` into a single self-contained HTML document.

    Path coordinates are board millimetres scaled by :data:`SCALE`, so the viewBox is the
    board's padded extent in the same units.  The ``scale(1,-1)`` group in the template
    flips Y once for the whole drawing, which is why the outline, copper and pads all use
    board coordinates directly.
    """
    payload = json.dumps(data.to_dict(), ensure_ascii=False, separators=(",", ":"))
    # Escape the closing script tag so embedded data can never terminate the block early.
    payload = payload.replace("</", "<\\/")
    scale = 1000.0
    view_x = data.origin_x * scale
    view_y = -(data.origin_y + data.height_mm) * scale
    view_width = data.width_mm * scale
    view_height = data.height_mm * scale
    stats = data.stats
    meta = (
        f"{stats['components']} 器件 · {stats['pads']} 焊盘 · {stats['nets']} 网络 "
        f"（{stats['multi_pad_nets']} 条多引脚）· 数据来源 {stats['origin']} · "
        f"板材范围 {data.width_mm:.1f} × {data.height_mm:.1f} mm"
    )
    return (
        _HTML_TEMPLATE.replace("__TITLE__", html.escape(data.title))
        .replace("__META__", html.escape(meta))
        .replace("__VBX__", f"{view_x:.0f}")
        .replace("__VBY__", f"{view_y:.0f}")
        .replace("__VBW__", f"{view_width:.0f}")
        .replace("__VBH__", f"{view_height:.0f}")
        .replace("__DATA__", payload)
    )


def write_viewer(
    data: ViewerData,
    output_html: str | Path,
) -> Path:
    """Write the viewer to ``output_html`` and return its path."""
    path = Path(output_html)
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(render_viewer_html(data), encoding="utf-8")
    return path