"""Average the weights of the k best checkpoints of a run (review of 6 December, top-3 checkpoint averaging).

train.py --keep-top-k K writes top_<epoch>.pt for the K best epochs by the selection rule and lists them in top_k.json.
This script averages their floating-point tensors (weights and batch-norm running statistics), takes integer buffers
(num_batches_tracked) from the best checkpoint, and writes a checkpoint in the same format as best.pt, so
score_official.py, postprocess.py and the container load it unchanged.

Usage:
  python average_checkpoints.py --run RUN_DIR [--k 3] [--out RUN_DIR/top3_avg.pt]
  python average_checkpoints.py --checkpoint a.pt b.pt c.pt --out avg.pt
"""
import argparse
import json
from pathlib import Path

import torch


def average(paths):
    cks = [torch.load(p, map_location="cpu", weights_only=False) for p in paths]
    states = [c["model"] for c in cks]
    keys = list(states[0])
    for s, p in zip(states[1:], paths[1:]):
        if list(s) != keys or any(s[k].shape != states[0][k].shape for k in keys):
            raise ValueError(f"{p} does not have the same tensors as {paths[0]}")
    if any(c.get("cfg") != cks[0].get("cfg") for c in cks[1:]):
        raise ValueError("the checkpoints come from runs with different configurations")
    avg = {}
    for k in keys:
        t = states[0][k]
        avg[k] = torch.stack([s[k].float() for s in states]).mean(0).to(t.dtype) if t.is_floating_point() else t.clone()
    return {"model": avg, "cfg": cks[0]["cfg"], "epoch": [c.get("epoch") for c in cks],
            "averaged_from": [str(p) for p in paths]}


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--run", default=None, help="run folder with top_k.json")
    ap.add_argument("--k", type=int, default=3)
    ap.add_argument("--checkpoint", nargs="*", default=[])
    ap.add_argument("--out", default=None)
    a = ap.parse_args()
    if a.run:
        top = json.load(open(Path(a.run) / "top_k.json"))
        if len(top) < a.k:
            raise SystemExit(f"{a.run}/top_k.json lists {len(top)} checkpoints, {a.k} asked")
        paths = [Path(a.run) / t["file"] for t in top[:a.k]]
        out = Path(a.out) if a.out else Path(a.run) / f"top{a.k}_avg.pt"
    else:
        if len(a.checkpoint) < 2 or not a.out:
            raise SystemExit("give --run, or at least two --checkpoint files and --out")
        paths, out = [Path(p) for p in a.checkpoint], Path(a.out)
    ck = average(paths)
    torch.save(ck, out)
    print(f"averaged epochs {ck['epoch']} into {out}")


if __name__ == "__main__":
    main()
