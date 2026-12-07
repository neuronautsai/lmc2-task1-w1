"""Re-score a trained checkpoint on the local validation split with the current proxy and the official-style proxy.

Usage: python score_official.py --checkpoint OUT_RUN/best.pt --out OUT_SCORE [--subset N]
       python score_official.py --checkpoint RUN_A/best.pt RUN_B/best.pt RUN_C/best.pt --out OUT_SCORE --window hann --overlap 128

Several checkpoints: every model and the mean of their predictions (ensemble) are scored in one pass, each in its own
subfolder of --out (named after the run folder and the checkpoint file, plus "ensemble"). --groups NAME=0,1,2 (indices
into --checkpoint) scores named member subsets instead of the single "ensemble", and the per-organelle table then shows
which variant is best for each organelle (mean of SSIM and PCC), for per-organelle member selection. --tta averages each model
over the 8 flips and 90-degree rotations of the input. --window and --overlap set the tile blending (default: the
Week 2 and 3 setting, linear with 64 px).

--split heldout --heldout-json RUN/heldout_studies.json scores the training studies a run held out for checkpoint
selection instead of the validation split, so member choices can be made without the reported images.

Inputs are read from the raw TIFFs with the declared rule (as in the Week 2 run), predictions come from the tiled
model, and the ground truth for the official-style metrics is the RAW target image. The current proxy columns
(proxy_ssim, proxy_pcc) are computed in the same pass on the normalized target, so they can be compared with the
Week 2 summary.csv. Official-style columns are described in official_metrics.py and are not official scores.
The lmc_* columns come from the organizers' own evaluator (lmc_official_metrics.py).

Container path (#333 review of 6 December): --postprocess PLAN.json applies a per-organelle plan (postprocess.py
format) to every variant, and --uint8 then writes round(255 p) as the container does, so the written file is scored.
--gpu-metrics computes the same columns with torch on the GPU (metrics_gpu.py, checked by verify_gpu_metrics.py).
--pred-cache DIR saves the ensemble prediction (float16, before post-processing) of every image as
DIR/<study>_<image_id>.npy, which postprocess.py --pred-cache reads instead of predicting again.
"""
import argparse
import json
import time
from pathlib import Path

import numpy as np
import pandas as pd
import tifffile
import torch

from config import MODALITIES, ORGANELLES, ChallengeConfig
from dataset import eval_dataset
from evaluate import score_image
from official_metrics import METRIC_COLUMNS, official_metrics
from postprocess import apply_all, check_plan
from predict import WINDOWS, predict_tta
from unet import unet_from_checkpoint


def retry(fn, tries=6, wait=5.0):
    """Drive mounts sometimes raise OSError (Errno 5) on a read. Retry with a growing pause before giving up."""
    for k in range(tries):
        try:
            return fn()
        except OSError as e:
            if k == tries - 1:
                raise
            print(f"read failed ({e}), retry {k + 1}/{tries - 1}", flush=True)
            time.sleep(wait * (k + 1))


def variant_name(path):
    p = Path(path)
    return f"{p.parent.name}_{p.stem}"


def invariance_check(raw, pred, n_images):
    """Affine rescaling of a prediction must not change the official-style scores (prediction is normalized by the evaluator)."""
    diffs = []
    for gt, p in zip(raw[:n_images], pred[:n_images]):
        a, b = official_metrics(gt, p), official_metrics(gt, p * 37.0 + 11.0)
        diffs.append(max(abs(a[k] - b[k]) for k in METRIC_COLUMNS if np.isfinite(a[k]) and np.isfinite(b[k])))
    return float(max(diffs)) if diffs else float("nan")


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--checkpoint", required=True, nargs="+", help="one or more checkpoints (several: also their ensemble)")
    ap.add_argument("--out", required=True)
    ap.add_argument("--subset", type=int, default=0, help="score only the first N validation images (0 = all)")
    ap.add_argument("--data-root", default=None)
    ap.add_argument("--pairs-csv", default=None)
    ap.add_argument("--modality-label", choices=["true", "unknown"], default="true", help="for a modality-conditioned model")
    ap.add_argument("--resume", action="store_true", help="continue from partial_rows.csv in --out")
    ap.add_argument("--window", choices=WINDOWS, default="linear", help="tile blending weight (see predict.py)")
    ap.add_argument("--overlap", type=int, default=None, help="tile overlap in px (default: config tile_overlap)")
    ap.add_argument("--tta", action="store_true", help="average over the 8 flips and 90-degree rotations")
    ap.add_argument("--groups", nargs="*", default=[], help="named ensembles NAME=i,j,... of --checkpoint indices")
    ap.add_argument("--split", choices=["val", "heldout"], default="val",
                    help="heldout: the held-out training studies of --heldout-json (for choices made without the val split)")
    ap.add_argument("--heldout-json", default=None, help="heldout_studies.json written by train.py --select-on heldout")
    ap.add_argument("--postprocess", default=None, help="per-organelle plan JSON applied to every variant")
    ap.add_argument("--uint8", action="store_true", help="score round(255 p) as the container writes it")
    ap.add_argument("--pred-cache", default=None, help="save the ensemble prediction of each image here (float16)")
    ap.add_argument("--gpu-metrics", action="store_true", help="same metrics computed with torch on the GPU (metrics_gpu.py)")
    a = ap.parse_args()
    if a.gpu_metrics:
        from metrics_gpu import official_metrics_gpu as metric_fn, score_image_gpu as proxy_fn
    else:
        metric_fn, proxy_fn = official_metrics, score_image
    plan = check_plan(json.load(open(a.postprocess))) if a.postprocess else {}
    kw = {}
    if a.data_root:
        kw["data_root"] = Path(a.data_root)
    if a.pairs_csv:
        kw["pairs_csv"] = Path(a.pairs_csv)
    cfg = ChallengeConfig(**kw)
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    overlap = cfg.tile_overlap if a.overlap is None else a.overlap
    models, epochs = [], []
    for c in a.checkpoint:
        ck = torch.load(c, map_location=device)
        models.append(unet_from_checkpoint(ck, device, len(MODALITIES) + 1))
        epochs.append(ck.get("epoch"))
    names = [variant_name(c) for c in a.checkpoint]
    assert len(set(names)) == len(names), f"checkpoint names must be unique: {names}"
    single = len(models) == 1
    groups = {}
    for g in a.groups:
        gname, idx = g.split("=")
        groups[gname] = [int(i) for i in idx.split(",")]
        assert gname not in names and all(0 <= i < len(models) for i in groups[gname]), f"bad group {g}"
    assert not (single and groups), "--groups needs several checkpoints"
    if not groups and not single:
        groups = {"ensemble": list(range(len(models)))}
    variants = names + list(groups)
    ds = eval_dataset(cfg, a.split, a.heldout_json)
    idxs = range(len(ds)) if not a.subset else range(min(a.subset, len(ds)))
    out = Path(a.out)
    outs = {v: out if single else out / v for v in variants}
    for o in outs.values():
        o.mkdir(parents=True, exist_ok=True)

    rows = {v: [] for v in variants}
    raw_keep = {v: [] for v in variants}
    pred_keep = {v: [] for v in variants}
    done = None
    if a.resume:
        for v in variants:
            f = outs[v] / "partial_rows.csv"
            prev = pd.read_csv(f) if f.exists() else pd.DataFrame(columns=["study", "image_id"])
            keys = set(zip(prev.study, prev.image_id))
            done = keys if done is None else done & keys
        for v in variants:  # keep only images scored for every variant, so all variants cover the same images
            f = outs[v] / "partial_rows.csv"
            if f.exists():
                prev = pd.read_csv(f)
                rows[v] = [r for r in prev.to_dict("records") if (r["study"], r["image_id"]) in done]
        print(f"resuming with {len(done)} images already scored", flush=True)
    done = done or set()
    for n, idx in enumerate(idxs):
        r = ds.df.iloc[idx]
        if (int(r.study), int(r.image_id)) in done:
            continue
        item = retry(lambda: ds[idx])
        x = item["input"][None].to(device)
        preds = {}
        for name, model in zip(names, models):
            mod = None
            if model.n_mod:
                mod = item["modality_id"] if a.modality_label == "true" else model.n_mod - 1
            preds[name] = predict_tta(model, x, cfg.tile_size, overlap, mod=mod, window=a.window, n_tta=8 if a.tta else 1)
        for gname, idx in groups.items():
            preds[gname] = np.mean([preds[names[i]] for i in idx], axis=0)
        if a.pred_cache:
            cache_key = "ensemble" if "ensemble" in preds else variants[-1]
            Path(a.pred_cache).mkdir(parents=True, exist_ok=True)
            np.save(Path(a.pred_cache) / f"{int(r.study)}_{int(r.image_id)}.npy", preds[cache_key].astype(np.float16))
        written = {}
        for v in variants:
            q = apply_all(preds[v], plan) if plan else preds[v]
            written[v] = np.round(np.clip(q, 0.0, 1.0) * 255.0).astype(np.uint8) if a.uint8 else q
        obs = item["observed"].numpy()
        raws = {}
        for k, organelle in enumerate(ORGANELLES):
            if obs[k]:
                path = cfg.data_root / f"Study_{int(r.study):02d}" / r[f"{organelle}_file"]
                raws[k] = retry(lambda: tifffile.imread(path)).astype(np.float64)
        for v in variants:
            pred = written[v]
            proxy = {x_["organelle"]: x_ for x_ in proxy_fn(np.asarray(pred, dtype=np.float32) / (255.0 if a.uint8 else 1.0),
                                                                item["target"].numpy(), obs)}
            for k, organelle in enumerate(ORGANELLES):
                if not obs[k]:
                    continue
                raw = raws[k]
                assert raw.shape == pred[k].shape, f"shape mismatch {r.study} {r.image_id} {organelle}"
                row = {"study": int(r.study), "image_id": int(r.image_id), "modality": r.modality, "organelle": organelle,
                       "proxy_ssim": proxy[organelle]["ssim"], "proxy_pcc": proxy[organelle]["pcc"]}
                row.update(metric_fn(raw, pred[k], organelle))
                rows[v].append(row)
                if len(raw_keep[v]) < 5:
                    raw_keep[v].append(raw)
                    pred_keep[v].append(pred[k].astype(np.float64))
        if (n + 1) % 50 == 0:
            for v in variants:
                pd.DataFrame(rows[v]).to_csv(outs[v] / "partial_rows.csv", index=False)
            print(f"{n + 1}/{len(idxs)} images", flush=True)

    pd.set_option("display.width", 200)
    cols = ["proxy_ssim", "proxy_pcc", *METRIC_COLUMNS]
    overview, per_org = {}, {}
    for v in variants:
        df = pd.DataFrame(rows[v])
        o = outs[v]
        df.to_csv(o / "per_image_official_scores.csv", index=False)
        summ = df.groupby("organelle")[cols].agg(["mean", "std"])
        summ.insert(0, ("n", "observed"), df.groupby("organelle").size())
        summ = summ.reindex(ORGANELLES)
        summ.to_csv(o / "summary_official.csv")
        by_mod = df.groupby(["modality", "organelle"])[cols].mean().assign(n=df.groupby(["modality", "organelle"]).size())
        by_mod.reset_index().to_csv(o / "by_modality_official.csv", index=False)
        by_study = df.groupby(["study", "organelle"])[cols].mean().assign(n=df.groupby(["study", "organelle"]).size())
        by_study.reset_index().to_csv(o / "by_study_official.csv", index=False)
        macro = {c: float(df.groupby("organelle")[c].mean().reindex(ORGANELLES).mean()) for c in cols}
        undefined = {c: int(df[c].isna().sum()) for c in cols}
        inv = invariance_check(raw_keep[v], pred_keep[v], 5)
        is_ens = v in groups
        members = groups[v] if is_ens else [names.index(v)]
        cks = [a.checkpoint[i] for i in members]
        uses_mod = any(models[i].n_mod for i in members)
        info = {"checkpoint": cks[0] if not is_ens else cks,
                "modality_label": a.modality_label if uses_mod else "not used",
                "epoch": epochs[members[0]] if not is_ens else [epochs[i] for i in members],
                "window": a.window, "overlap": overlap, "tta": a.tta, "split": a.split, "heldout_json": a.heldout_json,
                "postprocess": plan, "uint8": a.uint8, "gpu_metrics": a.gpu_metrics,
                "n_images": len(idxs), "n_rows": len(df),
                "macro_over_organelles": macro, "undefined_counts": undefined,
                "max_abs_change_under_affine_rescaling_of_prediction": inv,
                "assumptions": "off_*: SSIM data_range (1.0 or joint range) and distance definitions assumed. "
                               "lmc_*: the organizers' evaluator, see official_metrics.py"}
        json.dump(info, open(o / "official_score_info.json", "w"), indent=2)
        overview[v] = macro
        per_org[v] = df.groupby("organelle")[["off_ssim_dr1", "off_pcc"]].mean().reindex(ORGANELLES)
        print(f"===== {v}")
        print(summ.round(4).to_string())
        print(json.dumps(info, indent=2))
    if not single:
        ov = pd.DataFrame(overview).T[["off_ssim_dr1", "off_ssim_drjoint", "off_pcc", "off_mae", "off_cos", "off_euc"]]
        ov.to_csv(out / "overview_macro.csv")
        print("===== macro over organelles, all variants")
        print(ov.round(4).to_string())
        po = pd.concat({v: per_org[v] for v in variants}, axis=1)
        po.to_csv(out / "per_organelle_variants.csv")
        print("===== per organelle SSIM (data range 1) and PCC, all variants")
        print(po.round(4).to_string())
        score = pd.DataFrame({v: (per_org[v].off_ssim_dr1 + per_org[v].off_pcc) / 2 for v in variants})
        print("===== best variant per organelle (mean of SSIM and PCC on this split"
              + (", so the choice is optimistic)" if a.split == "val" else ", held-out training studies)"))
        print(pd.DataFrame({"best": score.idxmax(axis=1), "score": score.max(axis=1).round(4)}).to_string())


if __name__ == "__main__":
    main()
