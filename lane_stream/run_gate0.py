"""Очередь прогонов Gate 0: 2 воркера, пропуск уже готовых."""
import json, subprocess, sys, time
from pathlib import Path

HERE = Path(__file__).resolve().parent
VARIANTS = sys.argv[1].split(",") if len(sys.argv) > 1 else ["B0", "H_alt", "B3", "L1", "L1_noE"]
SEEDS = [int(x) for x in sys.argv[2].split(",")] if len(sys.argv) > 2 else [0, 1, 2]
STEPS = int(sys.argv[3]) if len(sys.argv) > 3 else 2000
TAG = sys.argv[4] if len(sys.argv) > 4 else "gate0"
WORKERS = int(sys.argv[5]) if len(sys.argv) > 5 else 2

jobs = [(v, s) for v in VARIANTS for s in SEEDS
        if not (HERE / "results" / f"gate0_{v}_{TAG}_s{s}.json").exists()]
print(f"jobs: {len(jobs)}", flush=True)
running = []
for v, s in jobs:
    while len(running) >= WORKERS:
        for p in list(running):
            if p.poll() is not None:
                running.remove(p)
        time.sleep(5)
    log = open(HERE / "results" / f"log_{v}_{TAG}_s{s}.txt", "w")
    p = subprocess.Popen([sys.executable, "-u", str(HERE / "train.py"),
                          "--variant", v, "--seed", str(s), "--steps", str(STEPS),
                          "--tag", TAG], stdout=log, stderr=subprocess.STDOUT)
    running.append(p)
    print(f"start {v} s{s}", flush=True)
for p in running:
    p.wait()
print("done", flush=True)
