"""Run the grid in configs/neural_grid.yaml.  Skips runs whose result.json exists, so it can
be re-started after a Colab disconnect.

    python scripts/run_neural_grid.py --only roberta-large deberta-v3-large --seeds 0
"""
from __future__ import annotations

import argparse
import os
import sys

import yaml

sys.path.insert(0, os.path.join(os.path.dirname(__file__), "..", "src"))
from fncr.neural.train_encoder import main as train  # noqa: E402


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--config", default="configs/neural_grid.yaml")
    ap.add_argument("--runs_dir", default="runs")
    ap.add_argument("--only", nargs="*", default=None)
    ap.add_argument("--seeds", nargs="*", type=int, default=None)
    ap.add_argument("--precision", default=None, help="override, e.g. fp16 on a T4")
    a = ap.parse_args()
    cfg = yaml.safe_load(open(a.config))
    d = cfg["defaults"]
    for run in cfg["runs"]:
        if a.only and run["name"] not in a.only:
            continue
        for seed in (a.seeds if a.seeds is not None else run.get("seeds", d["seeds"])):
            out = os.path.join(a.runs_dir, f"{run['name']}-s{seed}")
            if os.path.exists(os.path.join(out, "result.json")):
                print("skip", out)
                continue
            argv = ["--model", run["model"], "--out", out, "--seed", str(seed),
                    "--lr", str(run["lr"]), "--epochs", str(run.get("epochs", d["epochs"])),
                    "--max_length", str(run.get("max_length", d["max_length"])),
                    "--batch_size", str(run.get("batch_size", d["batch_size"])),
                    "--precision", a.precision or run.get("precision", d["precision"]),
                    "--loss", run.get("loss", d["loss"])] + [str(x) for x in run.get("extra", [])]
            if "teacher" in run:
                argv += ["--teacher_dir", os.path.join(a.runs_dir, f"{run['teacher']}-s{seed}")]
            print("run", out, " ".join(argv))
            train(argv)


if __name__ == "__main__":
    main()
