"""Rank-aware decision score of #333 (review of 6 December, item 1), on the organizers' evaluator columns (lmc_*).

The organizers' public evaluator computes 14 organelle and metric cells: SSIM, PCC, MAE, Euclidean and cosine distance
for Nucleus and Mitochondria, SSIM and PCC for Tubulin and Actin. On the forum the organizers wrote that this year all 5
metrics are used for all organelles (20 cells, --cells 20). For a candidate against a reference, each cell gives
    sign * (candidate mean - reference mean) / std,
with sign -1 for MAE, Euclidean and cosine distance (lower is better) and std the standard deviation (ddof 1) of that
cell over the three Run A seeds on the same split. The decision score is the mean over the cells. A cell is the mean
over the images where the organelle is observed. Candidate and reference are compared on the rows they share.

Inputs are the per-image CSVs written by score_official.py (per_image_official_scores.csv) or postprocess.py
(per_image_postprocess.csv, one row per setting in the "variant" column). A source is PATH, PATH@VARIANT, or
PATH@plan:PLAN.json (each organelle at the setting of a post-processing plan, for example the Mock 3 plan).

Compare configurations:
  python decision_score.py --std S42.csv S123.csv S456.csv --reference ensA=A.csv --candidate ensB=B.csv mock3=PP.csv@gamma=1.25
Choose post-processing per organelle on held-out rows (the setting with the largest positive contribution of its
organelle's cells, else none), and check a plan on validation rows:
  python decision_score.py --std S42.csv S123.csv S456.csv --choose PP_HELDOUT.csv --out OUT
  python decision_score.py --std S42v.csv S123v.csv S456v.csv --check-plan OUT/plan.json PP_VAL.csv --out OUT_VAL
The rows of mix_cached.py (a mix of two cached ensembles, settings such as mix=0.5,gamma=1.1) work the same way.
--cells 20 scores all 5 metrics for all 4 organelles (see official_metrics.X_COLUMNS). The default stays 14.
"""
import argparse
import json
from pathlib import Path

import numpy as np
import pandas as pd

from config import ORGANELLES

ALL_METRICS = ("ssim", "pcc", "mae", "euc", "cos")
CELLS14 = [(o, m) for o in ORGANELLES for m in (ALL_METRICS if o in ("Nucleus", "Mitochondria") else ("ssim", "pcc"))]
CELLS20 = [(o, m) for o in ORGANELLES for m in ALL_METRICS]
CELLS = CELLS14  # set by --cells
FALLBACK_USED = set()


def cell_values(df, o, m):
    """lmc_* of the organizers' evaluator. For a distance of Tubulin or Actin (20 cells only) the evaluator gives nothing:
    x_* (its formulas applied to every organelle), else off_* for rows written before x_* existed (same formulas on the
    same normalization, see official_metrics.py)."""
    d = df.loc[df.organelle == o]
    if m in ("ssim", "pcc") or o in ("Nucleus", "Mitochondria"):
        return d[f"lmc_{m}"]
    if f"x_{m}" in d.columns and d[f"x_{m}"].notna().all():
        return d[f"x_{m}"]
    assert f"off_{m}" in d.columns and d[f"off_{m}"].notna().all(), f"no x_{m} or off_{m} values for {o}"
    FALLBACK_USED.add(f"off_{m}")
    return d[f"off_{m}"]
SIGN = {"ssim": 1.0, "pcc": 1.0, "mae": -1.0, "euc": -1.0, "cos": -1.0}
KEY = ["study", "image_id", "organelle"]


def load(src):
    """PATH, PATH@VARIANT, or PATH@plan:PLAN.json (postprocess.py rows, each organelle at the plan's setting)."""
    path, _, variant = src.partition("@")
    df = pd.read_csv(path)
    if variant.startswith("plan:"):
        plan = json.load(open(variant[5:]))
        want = {o: variant_name(plan[o]) if o in plan else "none" for o in ORGANELLES}
        df = df[df.variant == df.organelle.map(want)]
        missing = [o for o in ORGANELLES if want[o] not in set(df[df.organelle == o].variant)]
        assert not missing, f"settings of the plan not found in {path} for {missing}"
    elif variant:
        assert "variant" in df.columns, f"{path} has no variant column"
        df = df[df.variant == variant]
        assert len(df), f"no rows for variant {variant!r} in {path}"
    return df


def cell_means(df):
    out = {}
    for o, m in CELLS:
        v = cell_values(df, o, m)
        out[(o, m)] = float(v.mean()) if len(v) else np.nan
    return pd.Series(out)


def seed_std(paths):
    assert len(paths) >= 2, "--std needs at least two seeds"
    dfs = [pd.read_csv(p) for p in paths]
    common = set.intersection(*[set(map(tuple, d[KEY].values)) for d in dfs])
    means = [cell_means(d[[tuple(k) in common for k in d[KEY].values]]) for d in dfs]
    return pd.concat(means, axis=1).std(axis=1, ddof=1), len(common)


def shared(a, b):
    keys = set(map(tuple, a[KEY].values)) & set(map(tuple, b[KEY].values))
    pick = lambda d: d[[tuple(k) in keys for k in d[KEY].values]]
    return pick(a), pick(b), len(keys)


def cell_z(cand, ref, std):
    c, r, n = shared(cand, ref)
    delta = cell_means(c) - cell_means(r)
    z = pd.Series({cell: SIGN[cell[1]] * delta[cell] / std[cell] if std[cell] > 0 else np.nan for cell in CELLS})
    return z, delta, n


def report(name, z, delta, n):
    tab = pd.DataFrame({"delta": delta, "z": z})
    tab.index = [f"{o} {m}" for o, m in tab.index]
    print(f"===== {name}: decision score {z.mean():+.3f} over {int(z.notna().sum())} cells, {n} shared rows")
    print(tab.round(4).to_string())
    return {"decision_score": float(z.mean()), "n_rows": n,
            "cells": {f"{o} {m}": {"delta": float(delta[(o, m)]), "z": float(z[(o, m)])} for o, m in CELLS}}


def organelle_contrib(pp, std, base="none"):
    """Per organelle and setting: sum of z over that organelle's cells against the unchanged prediction, / 14."""
    ref = pp[pp.variant == base]
    rows = []
    for v, g in pp.groupby("variant"):
        z, delta, n = cell_z(g, ref, std)
        for o in ORGANELLES:
            cells = [c for c in CELLS if c[0] == o]
            rows.append({"organelle": o, "variant": v, "contribution": float(z[cells].sum() / len(CELLS)),
                         **{f"z_{c[1]}": float(z[c]) for c in cells}})
    return pd.DataFrame(rows)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--std", nargs="+", required=True, help="per-image CSVs of the Run A seeds on this split")
    ap.add_argument("--reference", default=None, help="NAME=SOURCE")
    ap.add_argument("--candidate", nargs="*", default=[], help="NAME=SOURCE ...")
    ap.add_argument("--choose", default=None, help="postprocess.py per-image CSV (held-out) to choose a plan from")
    ap.add_argument("--check-plan", nargs=2, default=None, metavar=("PLAN", "PP_CSV"),
                    help="score a plan's settings per organelle on another split")
    ap.add_argument("--out", default=None)
    ap.add_argument("--cells", type=int, choices=[14, 20], default=14,
                    help="14: the ranked cells of the public evaluator (default). 20: all 5 metrics for all 4 organelles, as "
                         "the organizers announced for this edition on the forum")
    a = ap.parse_args()
    global CELLS
    CELLS = CELLS20 if a.cells == 20 else CELLS14
    print(f"decision score over {len(CELLS)} cells")
    std, n_std = seed_std(a.std)
    print(f"Run A seed std per cell ({n_std} shared rows):")
    print(pd.Series(std.values, index=[f"{o} {m}" for o, m in std.index]).round(5).to_string())
    out = Path(a.out) if a.out else None
    if out:
        out.mkdir(parents=True, exist_ok=True)
    result = {"cells": a.cells, "std_sources": a.std, "std": {f"{o} {m}": float(std[(o, m)]) for o, m in CELLS}}

    if a.reference:
        rname, rsrc = a.reference.split("=", 1)
        ref = load(rsrc)
        result["reference"] = {"name": rname, "source": rsrc}
        result["candidates"] = {}
        for c in a.candidate:
            cname, csrc = c.split("=", 1)
            z, delta, n = cell_z(load(csrc), ref, std)
            result["candidates"][cname] = {"source": csrc, **report(f"{cname} against {rname}", z, delta, n)}

    if a.choose:
        pp = pd.read_csv(a.choose)
        con = organelle_contrib(pp, std)
        best = con.sort_values("contribution").groupby("organelle").tail(1).set_index("organelle").reindex(ORGANELLES)
        chosen = {o: (best.loc[o, "variant"] if best.loc[o, "contribution"] > 0 else "none") for o in ORGANELLES}
        plan = {o: parse_variant(v) for o, v in chosen.items() if v != "none"}
        print("===== contribution to the decision score per organelle and setting (against none)")
        print(con.pivot(index="variant", columns="organelle", values="contribution").reindex(columns=ORGANELLES).round(4).to_string())
        print("chosen:", json.dumps(chosen))
        result["choose"] = {"source": a.choose, "chosen": chosen,
                            "contribution": {o: float(con[(con.organelle == o) & (con.variant == chosen[o])].contribution.iloc[0])
                                             for o in ORGANELLES}}
        if out:
            json.dump(plan, open(out / "plan.json", "w"), indent=2)
            con.to_csv(out / "contribution.csv", index=False)

    if a.check_plan:
        plan = json.load(open(a.check_plan[0]))
        pp = pd.read_csv(a.check_plan[1])
        con = organelle_contrib(pp, std)
        names = {o: variant_name(plan[o]) if o in plan else "none" for o in ORGANELLES}
        check = {o: float(con[(con.organelle == o) & (con.variant == names[o])].contribution.iloc[0]) for o in ORGANELLES}
        print("===== plan on this split, contribution per organelle (positive: same direction as the choice)")
        for o in ORGANELLES:
            print(f"{o:13s} {names[o]:28s} {check[o]:+.4f}")
        print(f"total {sum(check.values()):+.4f}")
        result["check_plan"] = {"plan": plan, "source": a.check_plan[1], "contribution": check,
                                "total": float(sum(check.values()))}
        if out:
            con.to_csv(out / "contribution.csv", index=False)
    if FALLBACK_USED:
        print("Tubulin and Actin distances from", sorted(FALLBACK_USED), "in rows without x_* columns")
    result["fallback_columns"] = sorted(FALLBACK_USED)
    if out:
        json.dump(result, open(out / "decision_score.json", "w"), indent=2)


def parse_variant(v):
    """'gamma=1.25' or 'offset=0.02,gamma=1.3' -> settings dict."""
    return {k: float(x) for k, x in (p.split("=") for p in v.split(","))}


def variant_name(settings):
    """Inverse of parse_variant, in the order postprocess.py and mix_cached.py write the names."""
    unknown = set(settings) - {"mix", "tv", "offset", "gamma"}
    assert not unknown, f"unknown setting(s) {sorted(unknown)}"
    keys = [k for k in ("mix", "tv", "offset", "gamma") if k in settings]
    return ",".join(f"{k}={settings[k]:g}" for k in keys)


if __name__ == "__main__":
    main()
