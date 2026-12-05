"""Stream the original's bytes for tensors the quantized checkpoint claims to keep unchanged, and compare."""

from __future__ import annotations

import concurrent.futures as cf
import threading
import time

from .hub import Source, readn

CHUNK = 8 << 20
MAX_GAP = 4 << 20  # coalesce tensors into one range request across gaps up to this size
MAX_RUN = 1 << 30


def run(orig: Source, quant: Source, names: list[str], workers: int = 4, log=print) -> dict:
    O, Q = orig.headers(), quant.headers()
    items = sorted(names, key=lambda n: (O[n].file, O[n].start))
    runs, cur = [], None
    for n in items:
        o = O[n]
        if cur and cur["file"] == o.file and o.start - cur["end"] <= MAX_GAP and cur["end"] - cur["start"] < MAX_RUN:
            cur["names"].append(n)
            cur["end"] = o.end
        else:
            cur = {"file": o.file, "start": o.start, "end": o.end, "names": [n]}
            runs.append(cur)

    total = sum(O[n].nbytes for n in items)
    results, lock, t0 = {}, threading.Lock(), time.time()
    done = [0]

    def do_run(r):
        i, tries = 0, 0
        while i < len(r["names"]):
            try:
                with orig.open_range(r["file"], O[r["names"][i]].start, r["end"]) as f:
                    pos = O[r["names"][i]].start
                    while i < len(r["names"]):
                        n = r["names"][i]
                        o, q = O[n], Q[n]
                        if o.start > pos:
                            readn(f, o.start - pos)
                        first, off = None, 0
                        with quant.open_range(q.file, q.start, q.end) as qf:
                            while off < o.nbytes:
                                k = min(CHUNK, o.nbytes - off)
                                a, b = readn(f, k), readn(qf, k)
                                if first is None and a != b:
                                    first = off + next(j for j in range(k) if a[j] != b[j])
                                off += k
                                with lock:
                                    done[0] += k
                        pos = o.end
                        results[n] = {"ok": first is None, "first_diff": first, "bytes": o.nbytes}
                        if first is not None:
                            log(f"MISMATCH {n} at byte {first}")
                        i, tries = i + 1, 0
            except Exception as e:  # resume the run at the tensor that failed
                tries += 1
                if tries > 8:
                    raise
                log(f"retry {r['file']} at {r['names'][i]}: {e!r}")
                time.sleep(5 * tries)

    stop = threading.Event()

    def progress():
        while not stop.wait(60):
            el = time.time() - t0
            log(f"bytes: {done[0] / 1e9:.2f}/{total / 1e9:.2f} GB, {done[0] / 1e6 / el:.1f} MB/s, {len(results)}/{len(items)} tensors")

    threading.Thread(target=progress, daemon=True).start()
    try:
        with cf.ThreadPoolExecutor(workers) as ex:
            for f in [ex.submit(do_run, r) for r in runs]:
                f.result()
    finally:
        stop.set()
    bad = sorted(n for n, v in results.items() if not v["ok"])
    log(f"bytes: {len(results)} tensors, {total / 1e9:.3f} GB compared, {len(bad)} mismatched, {time.time() - t0:.0f}s")
    return {"tensors": len(results), "bytes": total, "mismatched": bad, "results": results}
