"""Mix of two cached ensemble predictions, per organelle, scored with the organizers' evaluator (#333, review of 6
December, item 3: the item 4 ensemble against Run A and Mock 3, and per-organelle mix weights between the loss families).

Inputs are two folders of <study>_<image_id>.npy ensemble predictions (float16, before post-processing) written by
score_official.py --pred-cache or postprocess.py --pred-cache, for example A = the three Run A seeds and B = the three
item 4 seeds, both with 8x TTA and Hann 128. For every observed organelle and every setting
    p = (1 - mix) * A + mix * B,  then the optional gamma (postprocess.apply_postprocess),  then round(255 p) as uint8
is scored with the lmc_* columns. Settings are every mix weight of --mix times (no gamma and every --gamma). The rows
have the format of postprocess.py (one row per setting in the "variant" column), and the unchanged Run A ensemble
(mix 0, no gamma) is the variant "none", so decision_score.py can choose a setting per organelle (--choose), check a
plan on another split (--check-plan) and compare plans (PATH@plan:PLAN.json, PATH@mix=1 for B alone). A plan with a
mix weight is written as {"Nucleus": {"mix": 0.5, "gamma": 1.1}, ...}.

A prediction missing from a cache (for example after a lost Colab runtime) is computed with --ckpt-a or --ckpt-b
(mean of the models, --tta, Hann tiling, as score_official.py) and saved there. Without them a missing prediction is an
error. Images already in partial_rows.csv are not read again, so a finished run can be repeated without the caches.

Usage:
  python mix_cached.py --cache-a CACHE_A --cache-b CACHE_B --ckpt-a A1.pt A2.pt A3.pt --ckpt-b B1.pt B2.pt B3.pt --tta \
      --split heldout --heldout-json RUN/heldout_studies.json --mix 0 0.25 0.5 0.75 1 --gamma 1.1 1.2 1.25 \
      --out OUT --gpu-metrics --resume
"""
import argparse
import json
from pathlib import Path

import numpy as np
import pandas as pd

from config import ORGANELLES
from postprocess import apply_postprocess

LMC_COLUMNS = ("lmc_ssim", "lmc_pcc", "lmc_mae", "lmc_euc", "lmc_cos")


def variants(mix, gammas):
    out = []
    for w in mix:
        assert 0.0 <= w <= 1.0, f"mix weight {w} outside [0, 1]"
        for g in [None, *gammas]:
            s = {}
            if w:
                s["mix"] = float(w)
            if g:
                s["gamma"] = float(g)
            out.append((",".join(f"{k}={v:g}" for k, v in s.items()) or "none", s))
    names = [n for n, _ in out]
    assert len(set(names)) == len(names), f"duplicate settings {names}"
    return out


def mixed(a, b, w):
    if w == 0:
        return a
    if w == 1:
        return b
    return ((1.0 - w) * a + w * b).astype(np.float32)


def score_organelle(a, b, raw, organelle, settings, lmc_fn):
    """a, b: (H, W) float32 predictions of one organelle, raw: target as read from disk."""
    rows = []
    for name, s in settings:
        q = apply_postprocess(mixed(a, b, s.get("mix", 0.0)), {"gamma": s["gamma"]} if "gamma" in s else {})
        q8 = np.round(q * 255.0).astype(np.uint8)
        rows.append({"variant": name, **lmc_fn(organelle, raw, q8)})
    return rows


class CachedEnsemble:
    """Ensemble prediction of one image from a cache folder, computed and saved there when it is missing."""

    def __init__(self, cache, checkpoints, cfg, tta, window, overlap):
        self.cache, self.checkpoints, self.cfg = Path(cache), checkpoints or [], cfg
        self.tta, self.window, self.overlap = tta, window, overlap
        self.models, self.computed = None, 0

    def path(self, study, image_id):
        return self.cache / f"{study}_{image_id}.npy"

    def get(self, study, image_id, item_fn):
        f = self.path(study, image_id)
        if f.exists():
            return np.load(f).astype(np.float32)
        assert self.checkpoints, f"{f} missing and no checkpoints given to compute it"
        import torch
        from config import MODALITIES
        from predict import predict_tta
        from unet import unet_from_checkpoint
        device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
        if self.models is None:
            self.models = [unet_from_checkpoint(torch.load(c, map_location=device, weights_only=False), device,
                                                len(MODALITIES) + 1) for c in self.checkpoints]
        item = item_fn()
        x = item["input"][None].to(device)
        preds = []
        for m in self.models:
            mod = item["modality_id"] if getattr(m, "n_mod", 0) else None
            preds.append(predict_tta(m, x, self.cfg.tile_size, self.overlap, mod=mod, window=self.window,
                                     n_tta=8 if self.tta else 1))
        pred = np.mean(preds, axis=0).astype(np.float16)
        self.cache.mkdir(parents=True, exist_ok=True)
        np.save(f, pred)
        self.computed += 1
        return pred.astype(np.float32)


def main():
    import tifffile
    from config import ChallengeConfig
    from dataset import eval_dataset
    from predict import WINDOWS
    from score_official import retry

    ap = argparse.ArgumentParser()
    ap.add_argument("--cache-a", required=True, help="ensemble predictions of group A (mix 0)")
    ap.add_argument("--cache-b", required=True, help="ensemble predictions of group B (mix 1)")
    ap.add_argument("--ckpt-a", nargs="*", default=[], help="checkpoints of group A, for missing predictions")
    ap.add_argument("--ckpt-b", nargs="*", default=[], help="checkpoints of group B, for missing predictions")
    ap.add_argument("--tta", action="store_true", help="8x TTA for missing predictions (as the cached ones)")
    ap.add_argument("--window", choices=WINDOWS, default="hann")
    ap.add_argument("--overlap", type=int, default=128)
    ap.add_argument("--mix", type=float, nargs="+", default=[0.0, 0.25, 0.5, 0.75, 1.0], help="weights of group B")
    ap.add_argument("--gamma", type=float, nargs="*", default=[])
    ap.add_argument("--split", choices=["val", "heldout"], default="heldout")
    ap.add_argument("--heldout-json", default=None)
    ap.add_argument("--data-root", default=None)
    ap.add_argument("--pairs-csv", default=None)
    ap.add_argument("--subset", type=int, default=0)
    ap.add_argument("--out", required=True)
    ap.add_argument("--resume", action="store_true")
    ap.add_argument("--gpu-metrics", action="store_true", help="same metrics computed with torch on the GPU")
    a = ap.parse_args()
    assert 0.0 in a.mix, "--mix must contain 0 (the unchanged group A ensemble is the reference 'none')"
    if a.gpu_metrics:
        from metrics_gpu import lmc_metrics_gpu as lmc_fn
    else:
        from official_metrics import lmc_metrics as lmc_fn
    kw = {k: Path(v) for k, v in (("data_root", a.data_root), ("pairs_csv", a.pairs_csv)) if v}
    cfg = ChallengeConfig(**kw)
    settings = variants(a.mix, a.gamma)
    ds = eval_dataset(cfg, a.split, a.heldout_json)
    idxs = range(len(ds)) if not a.subset else range(min(a.subset, len(ds)))
    ens_a = CachedEnsemble(a.cache_a, a.ckpt_a, cfg, a.tta, a.window, a.overlap)
    ens_b = CachedEnsemble(a.cache_b, a.ckpt_b, cfg, a.tta, a.window, a.overlap)
    out = Path(a.out)
    out.mkdir(parents=True, exist_ok=True)
    part = out / "partial_rows.csv"
    rows, done = [], set()
    if a.resume and part.exists():
        prev = pd.read_csv(part)
        rows, done = prev.to_dict("records"), set(zip(prev.study, prev.image_id))
        print(f"resuming with {len(done)} images already scored", flush=True)
    todo = [i for i in idxs if (int(ds.df.iloc[i].study), int(ds.df.iloc[i].image_id)) not in done]
    for ens in (ens_a, ens_b):
        miss = sum(not ens.path(int(ds.df.iloc[i].study), int(ds.df.iloc[i].image_id)).exists() for i in todo)
        print(f"{ens.cache}: {len(todo) - miss} of {len(todo)} predictions cached, {miss} to compute", flush=True)
        assert not miss or ens.checkpoints, f"{miss} predictions missing in {ens.cache} and no checkpoints given"
    for n, idx in enumerate(idxs):
        r = ds.df.iloc[idx]
        key = (int(r.study), int(r.image_id))
        if key in done:
            continue
        item_fn = lambda: retry(lambda: ds[idx])
        pa, pb = ens_a.get(*key, item_fn), ens_b.get(*key, item_fn)
        assert pa.shape == pb.shape, f"cache shapes differ for {key}: {pa.shape} vs {pb.shape}"
        for k, organelle in enumerate(ORGANELLES):
            if not bool(r[f"{organelle}_obs"]):
                continue
            path = cfg.data_root / f"Study_{key[0]:02d}" / r[f"{organelle}_file"]
            raw = retry(lambda: tifffile.imread(path)).astype(np.float64)
            for res in score_organelle(pa[k], pb[k], raw, organelle, settings, lmc_fn):
                rows.append({"study": key[0], "image_id": key[1], "modality": r.modality, "organelle": organelle, **res})
        if (n + 1) % 20 == 0:
            pd.DataFrame(rows).to_csv(part, index=False)
            print(f"{n + 1}/{len(idxs)} images", flush=True)

    df = pd.DataFrame(rows)
    df.to_csv(part, index=False)
    df.to_csv(out / "per_image_mix.csv", index=False)
    keys = df[["study", "image_id", "organelle", "variant"]]
    assert not keys.duplicated().any(), "duplicate image, organelle and variant rows"
    assert len(df) == len(df[df.variant == "none"]) * len(settings), "not every setting scored for every row"
    summary = df.groupby(["organelle", "variant"])[list(LMC_COLUMNS)].mean().reset_index()
    summary["n"] = df.groupby(["organelle", "variant"]).size().values
    summary.to_csv(out / "summary_mix.csv", index=False)
    info = {"cache_a": a.cache_a, "cache_b": a.cache_b, "split": a.split, "heldout_json": a.heldout_json,
            "mix": a.mix, "gamma": a.gamma, "uint8": True, "gpu_metrics": a.gpu_metrics,
            "ckpt_a": a.ckpt_a, "ckpt_b": a.ckpt_b, "tta": a.tta, "window": a.window, "overlap": a.overlap,
            "computed_this_run": {"a": ens_a.computed, "b": ens_b.computed},
            "n_images": len(set(zip(df.study, df.image_id))), "n_rows_per_variant": int(len(df) / len(settings)),
            "variants": [n for n, _ in settings]}
    json.dump(info, open(out / "mix_info.json", "w"), indent=2)
    pd.set_option("display.width", 200)
    print("organizers' evaluator SSIM and PCC per organelle and setting")
    print(summary.pivot(index="variant", columns="organelle", values=["lmc_ssim", "lmc_pcc"]).round(4).to_string())


if __name__ == "__main__":
    main()
