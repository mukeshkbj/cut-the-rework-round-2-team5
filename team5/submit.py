"""Build submission/<arm>/<company> for a set from the reader's answers and the bare model's own output, plus cost.json.

python -m team5.submit --set data/open_round --labels labels/v4 --untrained out/untrained --out submission
"""
import argparse, glob, json, os, shutil, time
from team5.solve import ARMS, job, solve


def mean(rows, field): return round(sum(r[field] for r in rows.values()) / len(rows), 2)


def main():
    ap = argparse.ArgumentParser(); ap.add_argument("--set", required=True); ap.add_argument("--labels", required=True)
    ap.add_argument("--untrained", help="output of team5.bare"); ap.add_argument("--out", default="submission"); a = ap.parse_args()
    rows = json.load(open(f"{a.labels}/cost.json")); new = sorted(os.path.basename(co) for co in glob.glob(f"{a.set}/*") if os.path.basename(co) not in rows)
    if new: raise SystemExit(f"{a.labels} has no answers for {', '.join(new)}: run team5.infer on {a.set} first")
    shutil.rmtree(a.out, ignore_errors=True)
    for arm in ARMS:
        for co in sorted(glob.glob(f"{a.set}/*")):
            name = os.path.basename(co); t0 = time.time()
            job(name, lambda: solve(co, f"{a.out}/{arm}/{name}", "full" if arm.startswith("runs/") else arm, a.labels))
            if arm == "full": rows[name]["python_secs"] = round(time.time() - t0, 2)
        print(arm, flush=True)
    if a.untrained: shutil.copytree(a.untrained, f"{a.out}/untrained")
    cost = json.load(open("cost.json")); names = {os.path.basename(co) for co in glob.glob(f"{a.set}/*")}; rows = {c: r for c, r in rows.items() if c in names}
    cost["mean_per_company"] = {f: mean(rows, f) for f in ("questions", "new_questions", "tokens_in", "tokens_out", "secs", "python_secs")}; cost["per_company"] = rows
    json.dump(cost, open("cost.json", "w"), indent=1)


if __name__ == "__main__":
    main()
