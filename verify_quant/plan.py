"""Match every tensor of a quantized checkpoint to the original tensor it should derive from."""

from __future__ import annotations

import json
import re
from dataclasses import dataclass, field

from .hub import Source, TensorInfo

# Per-expert names in the quantized checkpoint, possibly fused 3-D in the original.
EXPERT_RE = re.compile(r"^(?P<prefix>.+\.experts)\.(?P<e>\d+)\.(?P<proj>gate_proj|up_proj|down_proj|w1|w3|w2)$")
FUSED = {  # per-expert projection -> (fused original name, which half of dim 1; None = whole)
    "gate_proj": ("gate_up_proj", 0), "w1": ("gate_up_proj", 0),
    "up_proj": ("gate_up_proj", 1), "w3": ("gate_up_proj", 1),
    "down_proj": ("down_proj", None), "w2": ("down_proj", None),
}
CODE_SUFFIXES = (".py", ".jinja")
IGNORED_CONFIG_KEYS = {"quantization_config", "transformers_version"}


@dataclass
class QuantEntry:
    fmt: str  # "nvfp4" | "fp8"
    base: str  # tensor name without ".weight"
    weight: str
    scale: str
    scale2: str | None = None
    input_scale: str | None = None
    orig: str | None = None  # original tensor name
    sel: list | None = None  # None = whole tensor; ["expert", e, row0, row1] = slice of a fused 3-D tensor
    shape: tuple = ()  # logical (unpacked) shape


@dataclass
class Plan:
    identical: list[str] = field(default_factory=list)  # same name, dtype, shape -> bytes must match
    quantized: list[QuantEntry] = field(default_factory=list)
    unmatched_quant: list[str] = field(default_factory=list)  # changed, and no verifier applies
    unused_orig: list[str] = field(default_factory=list)  # original tensors nothing derives from

    def resolved(self):
        return [q for q in self.quantized if q.orig]

    def unresolved(self):
        return [q for q in self.quantized if not q.orig]


def _resolve(base: str, shape: tuple, orig: dict[str, TensorInfo]):
    o = orig.get(base + ".weight")
    if o is not None and o.shape == shape:
        return base + ".weight", None
    m = EXPERT_RE.match(base)
    if m:
        fused, half = FUSED[m["proj"]]
        name = f"{m['prefix']}.{fused}"
        o = orig.get(name)
        if o is not None and len(o.shape) == 3:
            e = int(m["e"])
            n_exp, rows, cols = o.shape
            if e < n_exp:
                if half is None and (rows, cols) == shape:
                    return name, ["expert", e, 0, rows]
                if half is not None and rows % 2 == 0 and (rows // 2, cols) == shape:
                    r = rows // 2
                    return name, ["expert", e, half * r, half * r + r]
    return None, None


def _find_scale(base: str, quant: dict[str, TensorInfo]):
    """``base.weight_scale``, else the nearest parent's (a scale shared by sibling shards)."""
    parts = base.split(".")
    for i in range(len(parts), 0, -1):
        name = ".".join(parts[:i]) + ".weight_scale"
        if name in quant:
            return name
    return None


def build(orig: dict[str, TensorInfo], quant: dict[str, TensorInfo]) -> Plan:
    plan = Plan()
    used = set()
    for name, t in quant.items():
        if not name.endswith(".weight"):
            continue
        base = name[: -len(".weight")]
        s, s2, si = f"{base}.weight_scale", f"{base}.weight_scale_2", f"{base}.input_scale"
        if t.dtype == "U8" and len(t.shape) == 2 and s in quant and quant[s].dtype == "F8_E4M3" and s2 in quant:
            q = QuantEntry("nvfp4", base, name, s, s2, si if si in quant else None, shape=(t.shape[0], t.shape[1] * 2))
        elif t.dtype == "F8_E4M3" and (scale := _find_scale(base, quant)) and quant[scale].dtype == "F32":
            q = QuantEntry("fp8", base, name, scale, input_scale=si if si in quant else None, shape=t.shape)
        else:
            continue
        q.orig, q.sel = _resolve(base, q.shape, orig)
        plan.quantized.append(q)
        used |= {x for x in (q.weight, q.scale, q.scale2, q.input_scale) if x}
    for name, t in quant.items():
        if name in used:
            continue
        o = orig.get(name)
        if o is not None and (o.dtype, o.shape) == (t.dtype, t.shape):
            plan.identical.append(name)
        else:
            plan.unmatched_quant.append(name)
    referenced = set(plan.identical) | {q.orig for q in plan.quantized if q.orig}
    plan.unused_orig = sorted(set(orig) - referenced)
    return plan


def _diff(a, b, path=""):
    if isinstance(a, dict) and isinstance(b, dict):
        out = []
        for k in sorted(set(a) | set(b)):
            if not path and k in IGNORED_CONFIG_KEYS:
                continue
            out += _diff(a.get(k, "<missing>"), b.get(k, "<missing>"), f"{path}.{k}" if path else k)
        return out
    return [] if a == b else [path]


def compare_files(orig: Source, quant: Source) -> dict:
    """Non-weight files: config.json semantics, and which shared files differ (code files matter most)."""
    names_o, names_q = set(orig.file_names()), set(quant.file_names())
    skip = lambda n: n.endswith(".safetensors") or n.startswith(".") or "/." in n
    report = {"config_diff": None, "differ": [], "same": [], "unhashed": [], "only_quant": [], "only_orig": []}
    if "config.json" in names_o and "config.json" in names_q:
        report["config_diff"] = _diff(json.loads(orig.read_small("config.json")), json.loads(quant.read_small("config.json")))
    for n in sorted(names_o | names_q):
        if skip(n):
            continue
        if n not in names_q:
            report["only_orig"].append(n)
            continue
        if n not in names_o:
            report["only_quant"].append(n)
            continue
        kind = "sha256" if getattr(orig, "is_lfs")(n) or getattr(quant, "is_lfs")(n) else "git_oid"
        a, b = orig.digest(n, kind), quant.digest(n, kind)
        if a is None or b is None:
            report["unhashed"].append(n)
        else:
            report["same" if a == b else "differ"].append(n)
    report["code_differs"] = [n for n in report["differ"] + report["only_quant"] if n.endswith(CODE_SUFFIXES)]
    return report


def summarize(plan: Plan, orig: dict[str, TensorInfo], quant: dict[str, TensorInfo]) -> list[tuple]:
    gb = lambda names, H: sum(H[n].nbytes for n in names) / 1e9
    rows = [("identical (byte check)", len(plan.identical), gb(plan.identical, quant))]
    for fmt in ("nvfp4", "fp8"):
        qs = [q for q in plan.quantized if q.fmt == fmt]
        if qs:
            names = [x for q in qs for x in (q.weight, q.scale, q.scale2, q.input_scale) if x]
            rows.append((f"{fmt} re-derived from original", sum(1 for q in qs if q.orig), gb(set(names), quant)))
    rows.append(("quantized but no matching original", len(plan.unresolved()), gb([q.weight for q in plan.unresolved()], quant)))
    rows.append(("changed, no verifier (UNVERIFIED)", len(plan.unmatched_quant), gb(plan.unmatched_quant, quant)))
    rows.append(("original tensors not used", len(plan.unused_orig), gb(plan.unused_orig, orig)))
    return rows
