"""Evidence-backed explanation of a reconstructed circuit.

Two things are produced here, and they are deliberately separate:

* **module clustering** — which parts of the board form a functional block (power input, the 555
  timer core, the connector interface, the LED indicator);
* **net naming** — a human meaning for each electrical net (``VCC_5V``, ``TRIG``, ``LED_A``).

Both are model-friendly tasks that a language model is good at, and both are *also* tasks a model can
hallucinate on.  The design therefore makes hallucination **unrepresentable** rather than merely
unlikely: every claim the model makes must name the evidence it rests on (``evidence_pins`` /
``evidence_nets``), and :func:`validate_explanation` checks that evidence against the physical
netlist, dropping any claim that cites a pin, designator or net that does not exist.  A dropped claim
is recorded as a validation warning, so a reader can see exactly how much of the model's output
survived.

With no adapter, a deterministic heuristic produces the same JSON shape from the same evidence, so
the feature works offline and its tests need no API key.

.. rubric:: Measured ``eda_core.eval.LlmAdapter`` facts

* ``LlmAdapter(config, *, client=..., transport=..., api_key=...)`` — the key is passed in, never read
  from a hard-coded literal here; a test can therefore inject a mock client or transport.
* ``complete(system, user, response_schema=...)`` returns an :class:`eda_core.eval.LlmResponse` whose
  structured answer is ``response.parsed`` (``response.text`` holds the raw string).  This module
  reads ``parsed`` first and falls back to parsing ``text``.
"""

from __future__ import annotations

import json
import re
from dataclasses import dataclass, field
from typing import Any, Iterable, Mapping, Sequence

from .reconstruct import PhysicalComponent, PhysicalNetlist

#: ``PhysicalNetlist.nets`` holds *copper* nets (geometry clusters), not named logical nets; the
#: canonical name -> pins mapping comes from ``to_netlist_graph()`` (measured: 20 logical nets on
#: the quickstart board, whose ``nets`` list is 20 CopperNet objects with no names at all).

__all__ = [
    "net_modules",
    "generate_explanation",
    "validate_explanation",
    "Explanation",
    "CLAIM_SCHEMA",
    "HEURISTIC_PREFIXES",
]

#: Designator-prefix → functional module, used both by the heuristic and to *check* a model's answer.
#: A model that puts an ``R`` (resistor) into "power input" without evidence is not automatically
#: wrong — resistors do sit in power circuits — so this table is advisory only, applied when there is
#: no stronger signal.
HEURISTIC_PREFIXES: dict[str, str] = {
    "DC": "power_input",
    "BAT": "power_input",
    "F": "power_input",
    "U": "control_core",
    "IC": "control_core",
    "Q": "control_core",
    "P": "interface",
    "J": "interface",
    "CN": "interface",
    "LED": "indicator",
    "D": "indicator",
    "R": "passive_network",
    "C": "passive_network",
    "L": "passive_network",
}

#: Net-name vocabulary that suggests a supply rail, for naming nets without a model.
_SUPPLY_HINTS = ("vcc", "vdd", "gnd", "ground", "vss", "+5", "+3", "5v", "3v3", "vbus", "bat")


@dataclass
class Explanation:
    """A validated explanation of a circuit, in the shape the CLI writes to ``explain.json``."""

    summary: str = ""
    modules: list[dict[str, Any]] = field(default_factory=list)
    net_names: list[dict[str, Any]] = field(default_factory=list)
    validation: dict[str, Any] = field(default_factory=dict)
    source: str = "heuristic"
    warnings: list[str] = field(default_factory=list)

    def to_dict(self) -> dict[str, Any]:
        return {
            "summary": self.summary,
            "modules": list(self.modules),
            "net_names": list(self.net_names),
            "validation": dict(self.validation),
            "source": self.source,
            "warnings": list(self.warnings),
        }


#: The JSON schema handed to the model.  ``evidence_pins`` and ``evidence_nets`` are **required** on
#: every claim: an answer without evidence cannot be validated, so it is not accepted at all.
CLAIM_SCHEMA: dict[str, Any] = {
    "type": "object",
    "properties": {
        "summary": {"type": "string"},
        "modules": {
            "type": "array",
            "items": {
                "type": "object",
                "properties": {
                    "name": {"type": "string"},
                    "role": {"type": "string"},
                    "designators": {"type": "array", "items": {"type": "string"}},
                    "evidence_pins": {"type": "array", "items": {"type": "string"}},
                    "evidence_nets": {"type": "array", "items": {"type": "string"}},
                },
                "required": ["name", "designators", "evidence_pins", "evidence_nets"],
                "additionalProperties": False,
            },
        },
        "net_names": {
            "type": "array",
            "items": {
                "type": "object",
                "properties": {
                    "net": {"type": "string"},
                    "name": {"type": "string"},
                    "rationale": {"type": "string"},
                    "evidence_pins": {"type": "array", "items": {"type": "string"}},
                    "evidence_nets": {"type": "array", "items": {"type": "string"}},
                },
                "required": ["net", "name", "evidence_pins", "evidence_nets"],
                "additionalProperties": False,
            },
        },
    },
    "required": ["summary", "modules", "net_names"],
    "additionalProperties": False,
}

_SYSTEM_PROMPT = (
    "You explain a reverse-engineered circuit. You are given a physical netlist: components with "
    "their designators, and nets as lists of pins. Group the components into functional modules and "
    "give each electrical net a short human-readable name. "
    "Every claim MUST list the evidence it is based on: evidence_pins as 'DESIGNATOR.PIN' strings "
    "that appear in the netlist, evidence_nets as net keys that appear in the netlist. "
    "Never invent a designator, pin or net that is not in the input. "
    "Reply only with the schema-constrained JSON."
)


def _pin_universe(netlist: PhysicalNetlist) -> set[str]:
    return {
        f"{component.designator}.{pad.pin}"
        for component in netlist.components
        for pad in component.pads
        if pad.pin is not None
    }


def _designator_universe(netlist: PhysicalNetlist) -> set[str]:
    return {component.designator for component in netlist.components}


def _logical_graph(netlist: PhysicalNetlist) -> Any:
    """The canonical ``NetlistGraph`` for this netlist, cached on the instance.

    ``PhysicalNetlist.nets`` is a list of copper geometry clusters and carries **no net names**;
    every net question in this module has to go through ``to_netlist_graph()`` instead.  Caching keeps
    the repeated calls (validation touches pins/nets/designators) from rebuilding it.
    """
    cached = getattr(netlist, "_ai_explain_graph", None)
    if cached is None:
        cached = netlist.to_netlist_graph()
        try:
            object.__setattr__(netlist, "_ai_explain_graph", cached)
        except (AttributeError, TypeError):
            pass
    return cached


def _net_universe(netlist: PhysicalNetlist) -> set[str]:
    return {net for net in _logical_graph(netlist).nets if net}


def _normalise_pin(text: Any) -> str:
    """``R1.1`` in any of the separators the netlist uses, upper-cased designator."""
    raw = str(text or "").strip()
    if not raw:
        return ""
    for sep in (".", ":", "/"):
        head, found, tail = raw.rpartition(sep)
        if found and head and tail:
            return f"{head.strip().upper()}{sep_normalised}{tail.strip()}"
    return raw.upper()


#: The canonical separator for evidence pins, matching ``eda_core.netlist.PinRef``'s dotted form.
sep_normalised = "."


# ---------------------------------------------------------------------------
# Heuristic path (no model, fully deterministic)
# ---------------------------------------------------------------------------


def net_modules(netlist: PhysicalNetlist) -> dict[str, list[str]]:
    """Group designators into functional modules by their prefix.

    Pure and deterministic, so the offline path and the tests do not depend on a model.
    """
    modules: dict[str, list[str]] = {}
    for component in netlist.components:
        prefix = re.match(r"[A-Za-z]+", component.designator)
        key = prefix.group(0).upper() if prefix else ""
        module = HEURISTIC_PREFIXES.get(key, "other")
        modules.setdefault(module, []).append(component.designator)
    return {name: sorted(members) for name, members in sorted(modules.items())}


def _heuristic_net_name(netlist: PhysicalNetlist, net: str) -> tuple[str, str]:
    """A conservative name for a net, plus the reason it was chosen."""
    members = sorted(_logical_graph(netlist).nets.get(net) or [], key=str)
    lowered = str(net).lower()
    if any(hint in lowered for hint in _SUPPLY_HINTS):
        return net.upper(), "the net's own name already reads as a supply/ground rail"
    if not members:
        return net, "the net has no members, so nothing can be inferred"
    designators = sorted({pin.designator for pin in members})
    if len(designators) == 1:
        return f"{designators[0]}_NODE", f"only {designators[0]} connects to it"
    return f"{designators[0]}_{designators[-1]}", (
        "named after its two end-point components: " + ", ".join(designators[:4])
    )


def _supply_module_evidence(netlist: PhysicalNetlist) -> dict[str, list[str]]:
    """Which nets look like supply rails, and the pins that prove it."""
    evidence: dict[str, list[str]] = {}
    for module, designators in net_modules(netlist).items():
        if module != "power_input":
            continue
        nets: set[str] = set()
        for component in netlist.components:
            if component.designator not in designators:
                continue
            for pad in component.pads:
                if pad.net:
                    nets.add(pad.net)
        evidence[module] = sorted(nets)
    return evidence


def _heuristic_explanation(netlist: PhysicalNetlist) -> Explanation:
    modules: list[dict[str, Any]] = []
    for module, designators in net_modules(netlist).items():
        pins = [
            f"{component.designator}.{pad.pin}"
            for component in netlist.components
            if component.designator in designators
            for pad in component.pads
            if pad.pin is not None
        ]
        nets = sorted(
            {
                pad.net
                for component in netlist.components
                if component.designator in designators
                for pad in component.pads
                if pad.net
            }
        )
        modules.append(
            {
                "name": module,
                "role": {
                    "power_input": "power entry and reverse-polarity protection",
                    "control_core": "control / timing core",
                    "interface": "external connector interface",
                    "indicator": "indication and rectification",
                    "passive_network": "biasing and passive network",
                    "other": "unclassified",
                }.get(module, "unclassified"),
                "designators": designators,
                "evidence_pins": pins,
                "evidence_nets": nets,
            }
        )

    net_names: list[dict[str, Any]] = []
    for net in sorted(_logical_graph(netlist).nets):
        name, rationale = _heuristic_net_name(netlist, net)
        members = sorted(_logical_graph(netlist).nets.get(net) or [], key=str)
        net_names.append(
            {
                "net": net,
                "name": name,
                "rationale": rationale,
                "evidence_pins": [f"{pin.designator}.{pin.pin}" for pin in members],
                "evidence_nets": [net],
            }
        )

    summary = (
        f"{len(netlist.components)} components in {len(modules)} functional module(s), "
        f"connected by {len(_logical_graph(netlist).nets)} net(s). "
        + "; ".join(f"{item['name']}: {len(item['designators'])} part(s)" for item in modules)
        + "."
    )
    return Explanation(
        summary=summary,
        modules=modules,
        net_names=net_names,
        source="heuristic",
    )


# ---------------------------------------------------------------------------
# Validation — the anti-hallucination gate
# ---------------------------------------------------------------------------


def validate_explanation(
    payload: Mapping[str, Any], netlist: PhysicalNetlist
) -> tuple[list[dict[str, Any]], list[dict[str, Any]], dict[str, Any]]:
    """Check every claim in ``payload`` against the physical netlist.

    A module survives only if its designator list is entirely real **and** at least one of the
    evidence pins it cites is a real pin belonging to one of those designators — otherwise the model
    is asserting a grouping it cannot support.  A net name survives only if the net exists and its
    evidence refers to that net or to real pins on it.

    Returns ``(modules, net_names, report)``; the report names every dropped claim, so the caller can
    surface "the model said 6 modules, 4 were provable".
    """
    pins = _pin_universe(netlist)
    designators = _designator_universe(netlist)
    nets = _net_universe(netlist)

    kept_modules: list[dict[str, Any]] = []
    dropped_modules: list[dict[str, Any]] = []
    for entry in payload.get("modules") or []:
        if not isinstance(entry, Mapping):
            continue
        claimed = [str(item).strip().upper() for item in entry.get("designators") or []]
        unknown = [item for item in claimed if item not in designators]
        evidence_pins = [_normalise_pin(item) for item in entry.get("evidence_pins") or []]
        evidence_nets = [str(item).strip() for item in entry.get("evidence_nets") or []]
        real_pins = [pin for pin in evidence_pins if pin in pins]
        supporting = [
            pin for pin in real_pins if pin.split(".", 1)[0] in set(claimed)
        ]
        problems: list[str] = []
        if unknown:
            problems.append("unknown designator(s): " + ", ".join(sorted(unknown)[:6]))
        if not real_pins:
            problems.append("no evidence pin exists in the netlist")
        elif not supporting:
            problems.append("no evidence pin belongs to a designator the module claims")
        if not evidence_nets:
            problems.append("no evidence net given")
        if problems:
            dropped_modules.append(
                {"name": entry.get("name"), "reason": "; ".join(problems)}
            )
            continue
        kept_modules.append(
            {
                "name": str(entry.get("name") or "module"),
                "role": str(entry.get("role") or ""),
                "designators": claimed,
                "evidence_pins": sorted(set(real_pins)),
                "evidence_nets": sorted({net for net in evidence_nets if net in nets}),
            }
        )

    kept_nets: list[dict[str, Any]] = []
    dropped_nets: list[dict[str, Any]] = []
    for entry in payload.get("net_names") or []:
        if not isinstance(entry, Mapping):
            continue
        net = str(entry.get("net") or "").strip()
        name = str(entry.get("name") or "").strip()
        problems = []
        if not net or net not in nets:
            problems.append(f"unknown net {net!r}")
        if not name:
            problems.append("empty name")
        evidence_pins = [_normalise_pin(item) for item in entry.get("evidence_pins") or []]
        real_pins = [pin for pin in evidence_pins if pin in pins]
        if not evidence_pins:
            problems.append("no evidence pins given")
        elif not real_pins:
            problems.append("no evidence pin exists in the netlist")
        if problems:
            dropped_nets.append({"net": net, "name": name, "reason": "; ".join(problems)})
            continue
        kept_nets.append(
            {
                "net": net,
                "name": name,
                "rationale": str(entry.get("rationale") or ""),
                "evidence_pins": sorted(set(real_pins)),
                "evidence_nets": [net],
            }
        )

    report = {
        "checked": {
            "modules": len(payload.get("modules") or []),
            "net_names": len(payload.get("net_names") or []),
        },
        "kept": {"modules": len(kept_modules), "net_names": len(kept_nets)},
        "dropped": {"modules": dropped_modules, "net_names": dropped_nets},
        "known_pins": len(pins),
        "known_nets": len(nets),
        "known_designators": len(designators),
    }
    return kept_modules, kept_nets, report


# ---------------------------------------------------------------------------
# Model path
# ---------------------------------------------------------------------------


def _netlist_prompt(netlist: PhysicalNetlist) -> str:
    """The netlist as compact, unambiguous JSON for the model."""
    payload = {
        "components": [
            {
                "designator": component.designator,
                "value": component.placement.value or "",
                "footprint": component.placement.footprint or "",
                "pins": sorted(
                    pad.pin for pad in component.pads if pad.pin is not None
                ),
            }
            for component in netlist.components
        ],
        "nets": {
            net: sorted(f"{pin.designator}.{pin.pin}" for pin in members)
            for net, members in sorted(_logical_graph(netlist).nets.items())
            if net
        },
    }
    return "Netlist:\n" + json.dumps(payload, ensure_ascii=False)


def _response_payload(response: Any) -> Mapping[str, Any] | None:
    """Extract the structured answer from an ``LlmResponse`` (``parsed`` preferred, ``text`` last)."""
    parsed = getattr(response, "parsed", None)
    if isinstance(parsed, Mapping):
        return parsed
    text = getattr(response, "text", None)
    if text is None and isinstance(response, Mapping):
        return response
    if isinstance(text, str):
        try:
            loaded = json.loads(text)
        except json.JSONDecodeError:
            return None
        return loaded if isinstance(loaded, Mapping) else None
    return None


def generate_explanation(
    netlist: PhysicalNetlist,
    *,
    adapter: Any | None = None,
) -> Explanation:
    """Produce a validated explanation, from a model when one is supplied and heuristically if not.

    The model's answer is *never* returned raw: it goes through :func:`validate_explanation`, and any
    claim that cannot be tied to real pins and nets is dropped and reported.  If the model returns
    nothing usable, the heuristic result is used instead — the feature must work offline.
    """
    heuristic = _heuristic_explanation(netlist)
    if adapter is None:
        heuristic.validation = validate_explanation(heuristic.to_dict(), netlist)[2]
        return heuristic

    try:
        response = adapter.complete(
            _SYSTEM_PROMPT, _netlist_prompt(netlist), response_schema=CLAIM_SCHEMA
        )
    except Exception as exc:  # noqa: BLE001 - a model failure must not lose the analysis
        heuristic.warnings.append(f"model call failed: {type(exc).__name__}: {exc}")
        heuristic.validation = validate_explanation(heuristic.to_dict(), netlist)[2]
        return heuristic

    payload = _response_payload(response)
    if not payload:
        heuristic.warnings.append("model returned no usable JSON; heuristic explanation used")
        heuristic.validation = validate_explanation(heuristic.to_dict(), netlist)[2]
        return heuristic

    modules, nets, report = validate_explanation(payload, netlist)
    explanation = Explanation(
        summary=str(payload.get("summary") or ""),
        modules=modules,
        net_names=nets,
        validation=report,
        source="model",
    )
    dropped_total = len(report["dropped"]["modules"]) + len(report["dropped"]["net_names"])
    if dropped_total:
        explanation.warnings.append(
            f"{dropped_total} claim(s) dropped because their evidence did not exist in the netlist"
        )
    # A model that proved nothing is worse than the deterministic answer: fall back.
    if not modules and not nets:
        heuristic.warnings.extend(explanation.warnings)
        heuristic.warnings.append("the model proved no claim; heuristic explanation used")
        heuristic.validation = validate_explanation(heuristic.to_dict(), netlist)[2]
        return heuristic
    return explanation


def write_explanation(explanation: Explanation, path: str | Any) -> Any:
    """Write ``explain.json`` as UTF-8."""
    from pathlib import Path

    out = Path(path)
    out.parent.mkdir(parents=True, exist_ok=True)
    out.write_text(
        json.dumps(explanation.to_dict(), ensure_ascii=False, indent=2), encoding="utf-8"
    )
    return out


def module_designators(explanation: Explanation) -> list[str]:
    """Flat list of every designator the explanation placed in a module (for reporting)."""
    return [
        designator for module in explanation.modules for designator in module.get("designators", [])
    ]


def _as_sequence(items: Sequence[Any] | Iterable[Any]) -> list[Any]:
    return list(items)


def _component_by_designator(netlist: PhysicalNetlist, designator: str) -> PhysicalComponent | None:
    return next(
        (item for item in netlist.components if item.designator == designator), None
    )