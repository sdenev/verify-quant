"""Re-derive quantized tensors from the original weights, independently of the tool that produced them.

The verdict for each tensor rests on one question: rounding the original weights with the checkpoint's
*own* stored scales, do we get exactly the stored codes? Scales themselves are often chosen by a
calibration search (e.g. ModelOpt ``local_hessian``) and cannot be reproduced without its data, so they
are checked for plausibility instead: the dequantized tensor must stay close to the original, and how far
the scales sit from plain max calibration is reported.

Codes that differ are classed as *ties* when they are one level apart and the original value lies on the
rounding boundary between them (within ``tie_tol``): two correct implementations may break those
differently. Anything else is a real mismatch and fails the tensor.
"""

from __future__ import annotations

import collections
import queue
import threading
import time

import torch

from .hub import Source
from .plan import QuantEntry

TORCH_DTYPE = {
    "BF16": torch.bfloat16, "F16": torch.float16, "F32": torch.float32, "F64": torch.float64,
    "F8_E4M3": torch.float8_e4m3fn, "F8_E5M2": torch.float8_e5m2,
    "U8": torch.uint8, "I8": torch.int8, "I16": torch.int16, "I32": torch.int32, "I64": torch.int64,
}
E2M1_VALUES = [0.0, 0.5, 1.0, 1.5, 2.0, 3.0, 4.0, 6.0]
E2M1_BOUNDS = [0.25, 0.75, 1.25, 1.75, 2.5, 3.5, 5.0]
E2M1_MAX, E4M3_MAX = 6.0, 448.0


def to_tensor(buf, dtype: str, shape: tuple) -> torch.Tensor:
    t = torch.frombuffer(bytearray(buf) if isinstance(buf, bytes) else buf, dtype=TORCH_DTYPE[dtype])
    return t.view(shape) if shape else t.view(())


def _load(src: Source, info, device) -> torch.Tensor:
    return to_tensor(src.read(info.file, info.start, info.nbytes), info.dtype, info.shape).to(device)


def _sample_ratio(r: torch.Tensor) -> list[float]:
    r = r[torch.isfinite(r)].flatten()
    if r.numel() > 1_000_000:
        r = r[torch.randint(0, r.numel(), (1_000_000,), device=r.device)]
    return torch.quantile(r.float(), torch.tensor([0.0, 0.5, 1.0], device=r.device)).tolist() if r.numel() else [0, 0, 0]


def check_nvfp4(W: torch.Tensor, codes: torch.Tensor, ws: torch.Tensor, s2: torch.Tensor, tie_tol: float) -> dict:
    """W: original [rows, cols]; codes: packed uint8 [rows, cols/2], low nibble first; ws: FP8 [rows, cols/16]."""
    dev = W.device
    values = torch.tensor(E2M1_VALUES + [-v for v in E2M1_VALUES], device=dev)
    bounds = torch.tensor(E2M1_BOUNDS, device=dev)
    W = W.float()
    rows, cols = W.shape
    scale = ws.float() * s2.float()  # effective per-block scale, as ModelOpt computes it
    x = (W.view(rows, -1, 16) / scale.unsqueeze(-1)).view(rows, cols)
    a = x.abs().contiguous()
    lvl = torch.searchsorted(bounds, a, out_int32=True)  # ties at 0.25/1.25/2.5/5 round down (to even)
    lvl += ((a == 0.75) | (a == 1.75) | (a == 3.5)).int()  # ties at these round up (to even)
    mine = (lvl + ((x < 0).int() << 3)).to(torch.uint8)
    ref = torch.stack([codes & 15, codes >> 4], -1).view(rows, cols)
    mm = (mine != ref) & ~(((mine & 7) == 0) & ((ref & 7) == 0))  # +0 and -0 are the same value
    n_mm, ties, max_dist = int(mm.sum()), 0, 0.0
    if n_mm:
        l1, l2 = (mine[mm] & 7).int(), (ref[mm] & 7).int()
        same_sign = (mine[mm] >> 3) == (ref[mm] >> 3)
        adjacent = (same_sign & ((l1 - l2).abs() == 1)) | ((l1 <= 1) & (l2 <= 1))
        dist = (a[mm].unsqueeze(-1) - bounds).abs().min(-1).values
        tie = adjacent & (dist <= tie_tol)
        ties = int(tie.sum())
        max_dist = float(dist[tie].max()) if ties else 0.0
    deq = (values[ref.long()].view(rows, -1, 16) * scale.unsqueeze(-1)).view(rows, cols)
    blk_amax = W.view(rows, -1, 16).abs().amax(-1)
    nz = blk_amax > 0
    return {
        "codes": rows * cols, "mismatch": n_mm, "ties": ties, "real": n_mm - ties, "max_tie_dist": max_dist,
        "rel_err": float((deq - W).norm() / W.norm().clamp_min(1e-30)),
        "amax": float(W.abs().max()), "s2": float(s2),
        "blk_ratio": _sample_ratio(scale[nz] / (blk_amax[nz] / E2M1_MAX)),  # 1.0 = plain max calibration
    }


def check_fp8(W: torch.Tensor, q: torch.Tensor, scale: torch.Tensor, tie_tol: float) -> dict:
    """Per-tensor or per-row FP8 E4M3: q = fp8(W / scale)."""
    W = W.float()
    s = scale.float()
    if s.dim() == 1 and s.numel() == W.shape[0]:
        s = s[:, None]
    x = W / s
    mine = x.to(torch.float8_e4m3fn).view(torch.uint8)
    ref = q.view(torch.uint8)
    mm = (mine != ref) & ~(((mine & 0x7F) == 0) & ((ref & 0x7F) == 0))  # +0 and -0 are the same value
    n_mm, ties, max_dist = int(mm.sum()), 0, 0.0
    if n_mm:
        va, vb = mine[mm].view(torch.float8_e4m3fn).float(), ref[mm].view(torch.float8_e4m3fn).float()
        m1, m2 = (mine[mm] & 0x7F).int(), (ref[mm] & 0x7F).int()
        adjacent = (((mine[mm] >> 7) == (ref[mm] >> 7)) & ((m1 - m2).abs() == 1)) | ((m1 <= 1) & (m2 <= 1))
        mid = (va + vb) / 2
        dist = (x[mm] - mid).abs() / mid.abs().clamp_min(2**-9)
        tie = adjacent & (dist <= tie_tol)
        ties = int(tie.sum())
        max_dist = float(dist[tie].max()) if ties else 0.0
    deq = ref.view(torch.float8_e4m3fn).float() * s
    return {
        "codes": W.numel(), "mismatch": n_mm, "ties": ties, "real": n_mm - ties, "max_tie_dist": max_dist,
        "rel_err": float((deq - W).norm() / W.norm().clamp_min(1e-30)),
        "amax": float(W.abs().max()), "scale": s.flatten()[:1].item() if s.numel() == 1 else None,
    }


def run(orig: Source, quant: Source, entries: list[QuantEntry], device: str = "cuda", tie_tol: float = 1e-5,
        max_rel_err: float = 0.2, log=print) -> dict:
    O, Q = orig.headers(), quant.headers()
    jobs = collections.defaultdict(list)
    for e in entries:
        jobs[e.orig].append(e)
    order = sorted(jobs, key=lambda n: (O[n].file, O[n].start))
    total = sum(O[n].nbytes for n in order)
    pending: queue.Queue = queue.Queue(maxsize=2)

    def prefetch():
        try:
            for n in order:
                o = O[n]
                pending.put((n, to_tensor(orig.read_parallel(o.file, o.start, o.nbytes), o.dtype, o.shape)))
        except Exception as ex:  # surface download failures in the main thread
            pending.put((None, ex))

    threading.Thread(target=prefetch, daemon=True).start()
    results, t0, done = {}, time.time(), 0
    for k in range(len(order)):
        name, T = pending.get()
        if name is None:
            raise T
        done += O[name].nbytes
        T = T.to(device)
        agg = collections.Counter()
        worst = 0.0
        for e in jobs[name]:
            W = T if e.sel is None else T[e.sel[1], e.sel[2]:e.sel[3]]
            codes = _load(quant, Q[e.weight], device)
            if e.fmt == "nvfp4":
                r = check_nvfp4(W, codes, _load(quant, Q[e.scale], device), _load(quant, Q[e.scale2], device), tie_tol)
            else:
                r = check_fp8(W, codes, _load(quant, Q[e.scale], device), tie_tol)
            r.update(fmt=e.fmt, orig=e.orig, scale_name=e.scale)
            r["fail"] = r["real"] > 0 or r["rel_err"] > max_rel_err
            results[e.base] = r
            agg.update(codes=r["codes"], ties=r["ties"], real=r["real"], failed=int(r["fail"]))
            worst = max(worst, r["rel_err"])
        el = time.time() - t0
        verdict = "FAIL" if agg["failed"] else "ok  "
        log(f"[{k + 1}/{len(order)}] {verdict} {name}: {len(jobs[name])} tensors, real mismatches {agg['real']}, "
            f"ties {agg['ties']}/{agg['codes']}, worst rel err {worst:.3f}  ({done / 1e9:.1f}/{total / 1e9:.1f} GB, {done / 1e6 / el:.1f} MB/s)")
        del T
    return {"results": results, "scale_report": scale_report(results), "orig_bytes": total}


def scale_report(results: dict) -> dict:
    """How the stored scales compare with plain max calibration. Informational, not a verdict."""
    out = {}
    nv = [r for r in results.values() if r["fmt"] == "nvfp4"]
    if nv:
        ratios = [r["s2"] / (r["amax"] / (E2M1_MAX * E4M3_MAX)) for r in nv if r["amax"] > 0]
        out["nvfp4_scale2_equals_own_amax"] = sum(abs(x - 1) < 1e-6 for x in ratios)
        # fused gate/up pairs share one weight_scale_2 = max of both amaxes (vLLM requires it)
        by_pair = collections.defaultdict(list)
        for base, r in results.items():
            m = base.rsplit(".", 1)
            if r["fmt"] == "nvfp4" and m[-1] in ("gate_proj", "up_proj", "w1", "w3"):
                by_pair[m[0]].append(r)
        pairs = [rs for rs in by_pair.values() if len(rs) == 2]
        if pairs:
            pair_ok = sum(
                1 for rs in pairs
                if all(abs(r["s2"] / (max(x["amax"] for x in rs) / (E2M1_MAX * E4M3_MAX)) - 1) < 1e-6 for r in rs)
            )
            out["nvfp4_scale2_equals_gate_up_pair_amax"] = f"{pair_ok}/{len(pairs)} pairs"
        out["nvfp4_scale2_matches_max_calibration"] = f"{out['nvfp4_scale2_equals_own_amax']}/{len(nv)} tensors (own amax)"
        lo = min(r["blk_ratio"][0] for r in nv)
        hi = max(r["blk_ratio"][2] for r in nv)
        med = sorted(r["blk_ratio"][1] for r in nv)[len(nv) // 2]
        out["nvfp4_block_scale_vs_max_calibration"] = {"min": lo, "median": med, "max": hi}
    fp = collections.defaultdict(list)
    for r in results.values():
        if r["fmt"] == "fp8":
            fp[r["scale_name"]].append(r)
    for scale_name, rs in fp.items():
        s = rs[0]["scale"]
        if s is not None:
            amax = max(r["amax"] for r in rs)
            out[f"fp8 {scale_name}"] = {"tensors": len(rs), "scale": s, "max_calibration": amax / E4M3_MAX, "ratio": s / (amax / E4M3_MAX)}
    return out
