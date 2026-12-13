"""Container files for a mixture plan chosen by mix_cached.py and decision_score.py --choose (#333 item 3).

A plan such as {"Nucleus": {"mix": 0.75, "gamma": 1.25}, "Actin": {"gamma": 1.2}} means, per organelle,
p = (1 - mix) * mean(group A) + mix * mean(group B), then the optional gamma. inference.py computes a weighted mean of
the weight files listed in members.json and then applies postprocess.json, so the plan becomes:
  members.json      every file of group A with weight (1 - mix) / len(A), every file of group B with weight mix / len(B)
                    (files with weight 0 are left out, so an organelle with mix 0 uses group A only)
  postprocess.json  the gamma of each organelle that has one
Organelles missing from the plan use group A only, as the "none" setting of mix_cached.py does.

Usage:
  python make_mix_package.py --plan plan_mix_heldout/plan.json --group-a a42.pt a123.pt a456.pt \
      --group-b b42.pt b123.pt b456.pt --out PACKAGE_DIR
The names are the paths of the weight files relative to the model folder of the container.
"""
import argparse
import json
from pathlib import Path

from config import ORGANELLES


def package_files(plan, group_a, group_b):
    if not group_a or not group_b or set(group_a) & set(group_b):
        raise ValueError("group A and group B must be non-empty and disjoint")
    members, post = {}, {}
    for organelle in plan:
        if organelle not in ORGANELLES:
            raise ValueError(f"unknown organelle {organelle!r}")
        bad = set(plan[organelle]) - {"mix", "gamma"}
        if bad:
            raise ValueError(f"{organelle}: only mix and gamma are supported, got {sorted(bad)}")
    for organelle in ORGANELLES:
        s = plan.get(organelle, {})
        w = float(s.get("mix", 0.0))
        if not 0.0 <= w <= 1.0:
            raise ValueError(f"{organelle}: mix {w} outside [0, 1]")
        weights = {n: (1.0 - w) / len(group_a) for n in group_a}
        weights.update({n: w / len(group_b) for n in group_b})
        members[organelle] = {n: round(v, 12) for n, v in weights.items() if v > 0}
        if s.get("gamma"):
            post[organelle] = {"gamma": float(s["gamma"])}
    return members, post


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--plan", required=True)
    ap.add_argument("--group-a", nargs="+", required=True)
    ap.add_argument("--group-b", nargs="+", required=True)
    ap.add_argument("--out", required=True)
    a = ap.parse_args()
    members, post = package_files(json.load(open(a.plan)), a.group_a, a.group_b)
    out = Path(a.out)
    out.mkdir(parents=True, exist_ok=True)
    json.dump(members, open(out / "members.json", "w"), indent=2)
    json.dump(post, open(out / "postprocess.json", "w"), indent=2)
    print(json.dumps({"members": members, "postprocess": post}, indent=2))


if __name__ == "__main__":
    main()
