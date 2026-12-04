"""Summarise demo telemetry (web/telemetry/telemetry.jsonl): one block per browser session.

    python -m dicetracker.telemetry [--since-min 60]
"""
import argparse, json, statistics, time
from collections import defaultdict
from pathlib import Path

LOG = Path(__file__).resolve().parent.parent / "web" / "telemetry" / "telemetry.jsonl"


def med(v):
    v = [x for x in v if isinstance(x, (int, float))]
    return round(statistics.median(v), 1) if v else None


def main():
    ap = argparse.ArgumentParser(); ap.add_argument("--since-min", type=float, default=1e9)
    a = ap.parse_args()
    sess = defaultdict(list)
    for line in LOG.read_text().splitlines():
        try:
            r = json.loads(line)
        except Exception:
            continue
        if "sid" in r and time.time() - r.get("t", 0) < a.since_min * 60:
            sess[r["sid"]].append(r)
    for sid, rs in sorted(sess.items(), key=lambda kv: kv[1][0]["t"]):
        r0, ticks = rs[-1], [r for r in rs if r.get("tracking") and r["ms"].get("infer")]
        dev = "iPhone" if "iPhone" in r0["ua"] else "iPad" if "iPad" in r0["ua"] else "Android" if "Android" in r0["ua"] else "desktop"
        print(f"\nsession {sid}  {time.strftime('%H:%M:%S', time.localtime(rs[0]['t']))}  {dev}  {len(rs)} records, {r0['up']} s  view {r0['view']}  source {r0['src']}  cores {r0['cores']}  gpu {r0['gpu']}")
        print(f"  backend: {sorted({r['backend'] for r in rs})}  model: {r0['model']}  dice: {sorted({r['dice'] for r in rs})}")
        if ticks:
            print("  median ms: " + "  ".join(f"{k} {med([t['ms'].get(k) for t in ticks])}" for k in ("infer", "grab", "pre", "pnp", "render", "latency")) + f"   tracking fps {med([t['fps'] for t in ticks])}")
            print("  accuracy:  " + "  ".join(f"{k} {med([t['acc'].get(k) for t in ticks])}" for k in ("recall", "top", "sym", "kpPx", "tMm", "rotSym", "fp")))
        errs = [e for r in rs for e in r.get("errs", [])]
        if errs:
            print(f"  errors ({len(errs)}):", *sorted(set(errs))[:6], sep="\n    ")


if __name__ == "__main__":
    main()
