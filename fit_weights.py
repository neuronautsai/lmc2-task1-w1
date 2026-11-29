"""Mixture weights between two groups of models, chosen per organelle on held-out training studies (#333, I2I comment).

Group A and group B are each averaged (for example three ResNet34 seeds, and one ResNet50). For every image the
prediction is w * mean(A) + (1 - w) * mean(B) for each w of the grid, the optional post-processing plan is applied, and
the result is scored with the official-style metrics against the raw target. Per organelle, the weight with the highest
mean of SSIM and PCC is chosen (the rule train.py uses to keep best.pt). w = 1 is group A alone, w = 0 group B alone.

--split heldout scores the held-out training studies, which no model of either group trained on (all runs use the same
held-out groups, GroupShuffleSplit seed 42). --split val with --fixed '{"Nucleus": 0.5, ...}' scores chosen weights on
the validation split for the report, together with w = 1 and w = 0 for reference.

Outputs: per_image_weights.csv, summary_weights.csv, weights_selected.json, macro_weights.csv, and with --names-a and
--names-b a members.json for the container (file name -> weight, per organelle).

Usage:
  python fit_weights.py --group-a A1.pt A2.pt A3.pt --group-b B1.pt --split heldout --heldout-json RUN/heldout_studies.json \
      --tta --postprocess '{"Mitochondria": {"gamma": 1.25}}' --out OUT
  python fit_weights.py --group-a ... --group-b ... --split val --fixed OUT/weights_selected.json --tta --postprocess ... --out OUT2
"""
import argparse
import json
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

import numpy as np
import pandas as pd

from config import ORGANELLES
from postprocess import apply_postprocess, check_plan


def choose(summary):
    s = summary.assign(crit=0.5 * (summary.off_ssim_dr1 + summary.off_pcc))
    return {o: float(g.sort_values(["crit", "w_a"]).iloc[-1].w_a) for o, g in s.groupby("organelle")}


def members_json(weights, names_a, names_b):
    out = {}
    for o, w in weights.items():
        m = {}
        if w > 0:
            m.update({n: w / len(names_a) for n in names_a})
        if w < 1:
            m.update({n: (1 - w) / len(names_b) for n in names_b})
        out[o] = m
    return out


def main():
    import tifffile
    import torch
    from config import MODALITIES, ChallengeConfig
    from dataset import eval_dataset
    from official_metrics import METRIC_COLUMNS, official_metrics
    from predict import WINDOWS, predict_tta
    from score_official import retry
    from unet import unet_from_checkpoint

    ap = argparse.ArgumentParser()
    ap.add_argument("--group-a", nargs="+", required=True)
    ap.add_argument("--group-b", nargs="+", required=True)
    ap.add_argument("--grid", type=float, nargs="+", default=[0.0, 0.25, 0.5, 0.75, 1.0], help="weights of group A")
    ap.add_argument("--fixed", default=None, help="JSON file or string {organelle: w_a}, scored with w = 0 and 1")
    ap.add_argument("--split", choices=["val", "heldout"], default="heldout")
    ap.add_argument("--heldout-json", default=None)
    ap.add_argument("--data-root", default=None)
    ap.add_argument("--pairs-csv", default=None)
    ap.add_argument("--postprocess", default="{}", help="JSON string, applied after mixing (as in the container)")
    ap.add_argument("--names-a", nargs="*", default=None, help="file names of group A in the model tarball")
    ap.add_argument("--names-b", nargs="*", default=None)
    ap.add_argument("--tta", action="store_true")
    ap.add_argument("--window", choices=WINDOWS, default="hann")
    ap.add_argument("--overlap", type=int, default=128)
    ap.add_argument("--subset", type=int, default=0)
    ap.add_argument("--workers", type=int, default=4)
    ap.add_argument("--out", required=True)
    ap.add_argument("--resume", action="store_true")
    a = ap.parse_args()
    if a.split == "heldout" and not a.heldout_json:
        raise SystemExit("--split heldout needs --heldout-json")
    plan = check_plan(json.loads(a.postprocess))
    fixed = None
    if a.fixed:
        fixed = json.load(open(a.fixed)) if Path(a.fixed).exists() else json.loads(a.fixed)
        bad = set(fixed) - set(ORGANELLES)
        if bad:
            raise SystemExit(f"--fixed: unknown organelle(s) {sorted(bad)}")
    kw = {k: Path(v) for k, v in (("data_root", a.data_root), ("pairs_csv", a.pairs_csv)) if v}
    cfg = ChallengeConfig(**kw)
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    load = lambda c: unet_from_checkpoint(torch.load(c, map_location=device, weights_only=False), device, len(MODALITIES) + 1)
    models_a, models_b = [load(c) for c in a.group_a], [load(c) for c in a.group_b]
    ds = eval_dataset(cfg, a.split, a.heldout_json)
    idxs = range(len(ds)) if not a.subset else range(min(a.subset, len(ds)))
    out = Path(a.out)
    out.mkdir(parents=True, exist_ok=True)
    part = out / "partial_rows.csv"
    rows, done = [], set()
    if a.resume and part.exists():
        prev = pd.read_csv(part)
        rows, done = prev.to_dict("records"), set(zip(prev.study, prev.image_id))
        print(f"resuming with {len(done)} images already scored", flush=True)
    pool = ThreadPoolExecutor(max(1, a.workers))

    def group_mean(models, x, item):
        preds = []
        for m in models:
            mod = item["modality_id"] if getattr(m, "n_mod", 0) else None
            preds.append(predict_tta(m, x, cfg.tile_size, a.overlap, mod=mod, window=a.window, n_tta=8 if a.tta else 1))
        return np.mean(preds, axis=0)

    for n, idx in enumerate(idxs):
        r = ds.df.iloc[idx]
        if (int(r.study), int(r.image_id)) in done:
            continue
        item = retry(lambda: ds[idx])
        x = item["input"][None].to(device)
        pa, pb = group_mean(models_a, x, item), group_mean(models_b, x, item)
        for k, organelle in enumerate(ORGANELLES):
            if not bool(item["observed"][k]):
                continue
            grid = sorted({0.0, 1.0, float(fixed[organelle])}) if fixed and organelle in fixed else sorted(set(a.grid))
            path = cfg.data_root / f"Study_{int(r.study):02d}" / r[f"{organelle}_file"]
            raw = retry(lambda: tifffile.imread(path)).astype(np.float64)
            settings = plan.get(organelle, {})

            def score(w):
                p = apply_postprocess(w * pa[k] + (1.0 - w) * pb[k], settings)
                return {"w_a": w, **official_metrics(raw, p)}

            for res in pool.map(score, grid):
                rows.append({"study": int(r.study), "image_id": int(r.image_id), "modality": r.modality,
                             "organelle": organelle, **res})
        if (n + 1) % 20 == 0:
            pd.DataFrame(rows).to_csv(part, index=False)
            print(f"{n + 1}/{len(idxs)} images", flush=True)

    df = pd.DataFrame(rows)
    df.to_csv(out / "per_image_weights.csv", index=False)
    cols = list(METRIC_COLUMNS)
    summary = df.groupby(["organelle", "w_a"])[cols].mean().reset_index()
    summary["n"] = df.groupby(["organelle", "w_a"]).size().values
    summary.to_csv(out / "summary_weights.csv", index=False)
    chosen = {o: float(fixed[o]) for o in summary.organelle.unique() if o in fixed} if fixed else choose(summary)
    json.dump(chosen, open(out / "weights_selected.json", "w"), indent=2)
    present = [o for o in ORGANELLES if o in chosen]

    def at(o, w):
        return summary[(summary.organelle == o) & np.isclose(summary.w_a, w)][cols].iloc[0]

    macro = pd.DataFrame({
        "group A only (w = 1)": pd.DataFrame([at(o, 1.0) for o in present]).mean(),
        "group B only (w = 0)": pd.DataFrame([at(o, 0.0) for o in present]).mean(),
        "chosen per organelle": pd.DataFrame([at(o, chosen[o]) for o in present]).mean()}).T
    macro.to_csv(out / "macro_weights.csv")
    if a.names_a and a.names_b:
        if len(a.names_a) != len(a.group_a) or len(a.names_b) != len(a.group_b):
            raise SystemExit("--names-a and --names-b need one name per checkpoint")
        json.dump(members_json(chosen, a.names_a, a.names_b), open(out / "members.json", "w"), indent=2)
    json.dump({"group_a": a.group_a, "group_b": a.group_b, "split": a.split, "heldout_json": a.heldout_json,
               "tta": a.tta, "postprocess": plan, "grid": a.grid, "fixed": fixed, "chosen_w_a": chosen,
               "n_images": len(set(zip(df.study, df.image_id))),
               "rule": "per organelle, the weight of group A with the highest mean of SSIM and PCC"},
              open(out / "weights_info.json", "w"), indent=2)
    pd.set_option("display.width", 200)
    print("official-style SSIM (data range 1) and PCC per organelle and weight of group A")
    print(summary.pivot(index="w_a", columns="organelle", values=["off_ssim_dr1", "off_pcc"]).round(4).to_string())
    print("chosen weight of group A per organelle:", json.dumps(chosen))
    print("macro over organelles")
    print(macro[["off_ssim_dr1", "off_pcc", "off_mae", "off_cos", "off_euc"]].round(4).to_string())


if __name__ == "__main__":
    main()
