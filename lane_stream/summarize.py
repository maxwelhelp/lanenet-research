"""Сводка Gate 0: mean±std по сидам, точки 1000/2000, first90, равный loss."""

from __future__ import annotations

import json
import statistics as st
import sys
from pathlib import Path

HERE = Path(__file__).resolve().parent
TAG = sys.argv[1] if len(sys.argv) > 1 else "gate0"
BLOCKS = ("local", "register", "recall")


def load():
    out = {}
    for f in sorted((HERE / "results").glob(f"gate0_*_{TAG}_s*.json")):
        d = json.loads(f.read_text())
        out.setdefault(d["variant"], []).append(d)
    return out


def main():
    data = load()
    if not data:
        print("нет результатов")
        return
    print(f"{'variant':8s} {'n':>2s} {'params':>9s} {'s/step':>7s} "
          f"{'mean@1k':>9s} {'mean@2k':>9s} {'local@2k':>9s} {'reg@2k':>7s} "
          f"{'rec@2k':>7s} {'first90(l/r/q)':>16s}")
    for v, runs in data.items():
        def at(step, blk):
            vals = [r["acc_at"].get(str(step), {}).get(blk, float("nan")) for r in runs]
            return [x for x in vals if x == x]
        def fmt(xs):
            return f"{st.mean(xs):.3f}" if xs else "  -  "
        params = runs[0]["params"]
        sp = st.mean([r["seconds"] / max(1, r["steps"]) for r in runs])
        m1 = [st.mean([r["acc_at"][str(1000)][b] for b in BLOCKS]) for r in runs
              if "1000" in r["acc_at"]]
        m2 = [st.mean([r["acc_at"][str(2000)][b] for b in BLOCKS]) for r in runs
              if "2000" in r["acc_at"]]
        f90 = []
        for r in runs:
            f90.append("/".join(str(r["first90"][b]) for b in BLOCKS))
        print(f"{v:8s} {len(runs):2d} {params:9d} {sp:7.3f} {fmt(m1):>9s} "
              f"{fmt(m2):>9s} {fmt(at(2000,'local')):>9s} "
              f"{fmt(at(2000,'register')):>7s} {fmt(at(2000,'recall')):>7s}  "
              f"{';'.join(f90)}")
        eq = [(r["eq_step"], r["eq_acc"]) for r in runs if r.get("eq_acc")]
        if eq:
            print(f"         равный loss<=0.1: " + "; ".join(
                f"step {s}: mean {st.mean([a[b] for b in BLOCKS]):.3f} "
                f"(l {a['local']:.3f} r {a['register']:.3f} q {a['recall']:.3f})"
                for s, a in eq))


if __name__ == "__main__":
    main()
