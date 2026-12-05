"""verify-quant: prove a quantized checkpoint derives from its original weights."""

from __future__ import annotations

import argparse
import json
import re
import sys
import time

from . import __version__, plan as planmod
from .hub import open_source


def log(msg: str):
    print(time.strftime("%H:%M:%S"), msg, flush=True)


def _sources(args):
    orig, quant = open_source(args.original), open_source(args.quantized)
    log(f"original:  {orig.label}")
    log(f"quantized: {quant.label}")
    O, Q = orig.headers(), quant.headers()
    return orig, quant, O, Q, planmod.build(O, Q)


def _filter(names, pattern):
    if not pattern:
        return names
    rx = re.compile(pattern)
    return [n for n in names if rx.search(n)]


def cmd_plan(args) -> int:
    orig, quant, O, Q, p = _sources(args)
    print("\nTensor coverage of the quantized checkpoint:")
    for label, count, gb in planmod.summarize(p, O, Q):
        print(f"  {gb:9.3f} GB {count:7d}  {label}")
    if p.unmatched_quant:
        print("  changed tensors with no verifier, e.g.:", ", ".join(p.unmatched_quant[:5]))
    if p.unresolved():
        print("  quantized tensors with no matching original, e.g.:", ", ".join(q.base for q in p.unresolved()[:5]))
    if p.unused_orig:
        print("  original tensors nothing derives from, e.g.:", ", ".join(p.unused_orig[:5]))
    files = planmod.compare_files(orig, quant)
    print("\nNon-weight files:")
    cd = files["config_diff"]
    print("  config.json:", "not in both" if cd is None else ("same apart from quantization_config" if not cd else f"DIFFERS in {cd}"))
    print(f"  {len(files['same'])} identical, {len(files['differ'])} differ: {files['differ']}")
    if files["only_quant"]:
        print("  only in quantized:", files["only_quant"])
    if files["unhashed"]:
        print("  too large to hash:", files["unhashed"])
    if files["code_differs"]:
        print("  !! code files that differ or are new (they run with trust_remote_code):", files["code_differs"])
    if args.json:
        json.dump({"original": orig.label, "quantized": quant.label, "summary": planmod.summarize(p, O, Q), "files": files,
                   "unmatched_quant": p.unmatched_quant, "unresolved": [q.base for q in p.unresolved()],
                   "unused_orig": p.unused_orig}, open(args.json, "w"), indent=1)
    return 0


def cmd_bytes(args) -> int:
    from . import bytecheck

    orig, quant, O, Q, p = _sources(args)
    names = _filter(p.identical, args.include)
    log(f"bytes: {len(names)} tensors claimed unchanged, {sum(O[n].nbytes for n in names) / 1e9:.3f} GB to stream")
    r = bytecheck.run(orig, quant, names, workers=args.workers, log=log)
    if args.json:
        json.dump({"original": orig.label, "quantized": quant.label, **r}, open(args.json, "w"), indent=0)
    print("PASS" if not r["mismatched"] else f"FAIL: {len(r['mismatched'])} tensors differ")
    return 1 if r["mismatched"] else 0


def cmd_requant(args) -> int:
    from . import requant

    orig, quant, O, Q, p = _sources(args)
    entries = [q for q in p.resolved() if not args.include or re.search(args.include, q.weight)]
    unresolved = [q.base for q in p.unresolved() if not args.include or re.search(args.include, q.weight)]
    log(f"requant: {len(entries)} quantized tensors from {len({q.orig for q in entries})} original tensors"
        + (f"; {len(unresolved)} have no matching original" if unresolved else ""))
    r = requant.run(orig, quant, entries, device=args.device, tie_tol=args.tie_tol, max_rel_err=args.max_rel_err, log=log)
    failed = sorted(b for b, x in r["results"].items() if x["fail"])
    res = r["results"].values()
    print(f"\n{len(r['results'])} tensors re-derived; real code mismatches {sum(x['real'] for x in res)}, "
          f"ties {sum(x['ties'] for x in res)} of {sum(x['codes'] for x in res)} codes "
          f"(max distance to boundary {max((x['max_tie_dist'] for x in res), default=0):.2e}); "
          f"worst relative error {max((x['rel_err'] for x in res), default=0):.3f}")
    print("Scales vs plain max calibration (informational):")
    for k, v in r["scale_report"].items():
        print(f"  {k}: {v}")
    for b in failed[:10]:
        x = r["results"][b]
        print(f"  FAILED {b}: {x['real']} real code mismatches, relative error {x['rel_err']:.3f}")
    if args.json:
        json.dump({"original": orig.label, "quantized": quant.label, "unresolved": unresolved, **r}, open(args.json, "w"))
    if failed:
        print(f"FAIL: {len(failed)} tensors")
        return 1
    if unresolved:
        print(f"INCOMPLETE: {len(unresolved)} quantized tensors had no original to check against")
        return 2
    print("PASS")
    return 0


def main(argv=None) -> int:
    ap = argparse.ArgumentParser(prog="verify-quant", description=__doc__)
    ap.add_argument("--version", action="version", version=__version__)
    sub = ap.add_subparsers(dest="cmd", required=True)

    def common(p):
        p.add_argument("original", help="Hub repo (org/name[@revision]) or local directory of the original checkpoint")
        p.add_argument("quantized", help="Hub repo (org/name[@revision]) or local directory of the quantized checkpoint")
        p.add_argument("--json", help="write a full report to this file")

    p = sub.add_parser("plan", help="match tensors, compare configs and code files; downloads only headers")
    common(p)
    p.set_defaults(fn=cmd_plan)

    p = sub.add_parser("bytes", help="byte-compare the tensors the quantized checkpoint keeps unchanged")
    common(p)
    p.add_argument("--include", help="only tensors whose full name (e.g. ...weight) matches this regex")
    p.add_argument("--workers", type=int, default=4)
    p.set_defaults(fn=cmd_bytes)

    p = sub.add_parser("requant", help="re-derive NVFP4 / FP8 tensors from the original weights (needs torch)")
    common(p)
    p.add_argument("--include", help="only tensors whose full name (e.g. ...weight) matches this regex")
    p.add_argument("--device", default="cuda", help="torch device (default cuda; cpu works, slowly)")
    p.add_argument("--tie-tol", type=float, default=1e-5, help="how close to a rounding boundary a differing code may be")
    p.add_argument("--max-rel-err", type=float, default=0.2, help="fail a tensor whose dequantized error exceeds this")
    p.set_defaults(fn=cmd_requant)

    args = ap.parse_args(argv)
    return args.fn(args)


if __name__ == "__main__":
    sys.exit(main())
