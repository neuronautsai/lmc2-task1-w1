"""Check metrics_gpu.py against the CPU metric functions on real images, before the GPU path is used.

For the first N images that have an ensemble prediction in --pred-cache (written by score_official.py --pred-cache),
every observed organelle is scored with official_metrics (off_* and the organizers' lmc_* evaluator) on the CPU and on
the GPU, for the prediction as the container writes it (uint8) and for one post-processed variant. Prints the largest
relative difference per column and fails if any is above --tol.

Usage: python verify_gpu_metrics.py --split heldout --heldout-json RUN/heldout_studies.json --pred-cache DIR --n 5
"""
import argparse
from pathlib import Path

import numpy as np
import tifffile

from config import ORGANELLES, ChallengeConfig
from dataset import eval_dataset
from metrics_gpu import official_metrics_gpu
from official_metrics import METRIC_COLUMNS, X_COLUMNS, official_metrics

METRIC_COLUMNS = (*METRIC_COLUMNS, *X_COLUMNS)
from postprocess import apply_postprocess


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--split", choices=["val", "heldout"], default="heldout")
    ap.add_argument("--heldout-json", default=None)
    ap.add_argument("--pairs-csv", default=None)
    ap.add_argument("--pred-cache", required=True)
    ap.add_argument("--n", type=int, default=5)
    ap.add_argument("--tol", type=float, default=1e-9)
    a = ap.parse_args()
    cfg = ChallengeConfig(**({"pairs_csv": Path(a.pairs_csv)} if a.pairs_csv else {}))
    ds = eval_dataset(cfg, a.split, a.heldout_json)
    worst, n_img, n_rows = {c: 0.0 for c in METRIC_COLUMNS}, 0, 0
    for idx in range(len(ds)):
        r = ds.df.iloc[idx]
        f = Path(a.pred_cache) / f"{int(r.study)}_{int(r.image_id)}.npy"
        if not f.exists():
            continue
        pred = np.load(f).astype(np.float32)
        for k, organelle in enumerate(ORGANELLES):
            name = r.get(f"{organelle}_file")
            if not isinstance(name, str) or not name:
                continue
            raw = tifffile.imread(cfg.data_root / f"Study_{int(r.study):02d}" / name).astype(np.float64)
            for q in (pred[k], apply_postprocess(pred[k], {"offset": 0.02, "gamma": 1.3})):
                q8 = np.round(np.clip(q, 0, 1) * 255.0).astype(np.uint8)
                c, g = official_metrics(raw, q8, organelle), official_metrics_gpu(raw, q8, organelle)
                for col in METRIC_COLUMNS:
                    x, y = c[col], g[col]
                    if np.isnan(x) and np.isnan(y):
                        continue
                    if np.isnan(x) != np.isnan(y):
                        raise SystemExit(f"FAIL {organelle} {col}: cpu {x} gpu {y}")
                    worst[col] = max(worst[col], abs(x - y) / max(1.0, abs(x)))
                n_rows += 1
        n_img += 1
        if n_img >= a.n:
            break
    assert n_img > 0, "no cached predictions found"
    for col, v in worst.items():
        print(f"{col:18s} max relative difference {v:.2e}")
    bad = {c: v for c, v in worst.items() if v > a.tol}
    print(f"{n_img} images, {n_rows} organelle and variant rows:", "FAIL" if bad else "PASS")
    if bad:
        raise SystemExit(1)


if __name__ == "__main__":
    main()
