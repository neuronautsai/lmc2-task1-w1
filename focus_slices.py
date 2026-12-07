"""Off-focus transmitted-light slices for focus augmentation (#333, review of 6 December, item 5).

The organizers wrote on the challenge forum that the Task 1 input "can be at any Z value" of the stack (topic
"Task 1 - Z0") and that the z deviation of each test image is kept for the analysis of the final paper (topic "Test set
plane sampling: additional info requested"). Training used only the best-focus slice. For every training image this
script picks up to --per-image slices at best focus + d, d in --offsets (default -4 to -1 and 1 to 4, the range of the
review), among the offsets its stack has, half below and half above best focus where possible, with a fixed seed per
image. Each slice is normalized with the declared input rule (as channel 0 of prepare_dataset.py) and the slices are
written as <stem>_focus.npy, shape (K, H, W) float16, with focus_index.csv (stem, K, offsets, z_best). train.py
--focus-aug-p P --focus-dir DIR then takes the input of a training crop from one of these slices with probability P.

The slice at offset d is the transmitted-light file of the same study, image and channel with z = z_in + d, z_in being
the z of the training input file, both from the data manifest (inspect_data.py, columns study, image_id, channel, z,
filename, kind), as in defocus_eval.py.

Usage:
  python focus_slices.py build --manifest MANIFEST --pairs-csv PAIRS --out /content/focus --shards-dir DRIVE/focus_shards
  python focus_slices.py restore --shards-dir DRIVE/focus_shards --out /content/focus
"""
import argparse
import dataclasses
import json
import os
import tarfile
import time
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

import numpy as np
import pandas as pd
import tifffile

from config import ChallengeConfig
from dataset import load_pairs, normalize


def stem_of(r):
    return f"{int(r.study):02d}_{int(r.image_id):05d}"


def pick_offsets(available, per_image, seed):
    """Up to per_image offsets, half below and half above best focus where the stack allows, drawn with seed."""
    rng = np.random.default_rng(seed)
    neg = sorted(d for d in available if d < 0)
    pos = sorted(d for d in available if d > 0)
    k_neg = min(len(neg), per_image // 2)
    k_pos = min(len(pos), per_image - k_neg)
    k_neg = min(len(neg), per_image - k_pos)  # fill from the other side if one side is short
    chosen = list(rng.choice(neg, k_neg, replace=False)) if k_neg else []
    chosen += list(rng.choice(pos, k_pos, replace=False)) if k_pos else []
    return sorted(int(d) for d in chosen)


def build_one(cfg, r, tl, out, offsets, per_image, seed):
    stem = stem_of(r)
    path = out / f"{stem}_focus.npy"
    key = (int(r.study), str(r.in_file))
    if key not in tl.index:
        return {"stem": stem, "k": 0, "offsets": "", "z_best": None, "note": "input not in manifest"}
    ref = tl.loc[key]
    stack = tl[(tl.study_ == int(r.study)) & (tl.image_id == ref.image_id) & (tl.channel == ref.channel)]
    zs = {int(z): f for z, f in zip(stack.z, stack.filename_)}
    z_best = int(ref.z)
    chosen = pick_offsets([d for d in offsets if z_best + d in zs], per_image, seed + 100000 * int(r.study) + int(r.image_id))
    row = {"stem": stem, "k": len(chosen), "offsets": " ".join(map(str, chosen)), "z_best": z_best, "note": ""}
    if not chosen or path.exists():
        return row
    base = cfg.data_root / f"Study_{int(r.study):02d}"
    arr = None
    for k, d in enumerate(chosen):
        x = normalize(np.squeeze(tifffile.imread(base / zs[z_best + d])), cfg.p_low, cfg.p_high)
        if arr is None:
            arr = np.zeros((len(chosen),) + x.shape, dtype=np.float16)
        assert x.shape == arr.shape[1:], f"shape mismatch in the stack of {stem}"
        arr[k] = x
    tmp = path.with_suffix(".tmp.npy")
    np.save(tmp, arr)
    os.replace(tmp, path)
    return row


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("mode", choices=["build", "restore"])
    ap.add_argument("--out", required=True)
    ap.add_argument("--manifest", default=None)
    ap.add_argument("--pairs-csv", default=None)
    ap.add_argument("--data-root", default=None)
    ap.add_argument("--offsets", type=int, nargs="+", default=[-4, -3, -2, -1, 1, 2, 3, 4])
    ap.add_argument("--per-image", type=int, default=4)
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--splits", nargs="+", default=["train"])
    ap.add_argument("--workers", type=int, default=16)
    ap.add_argument("--shards-dir", default=None)
    ap.add_argument("--n-shards", type=int, default=8)
    a = ap.parse_args()
    out = Path(a.out)
    out.mkdir(parents=True, exist_ok=True)
    if a.mode == "restore":
        t0 = time.time()
        for shard in sorted(Path(a.shards_dir).glob("focus_shard_*.tar")):
            with tarfile.open(shard) as tar:
                tar.extractall(out, filter="data")
        for name in ("focus_index.csv", "focus_info.json"):
            (out / name).write_bytes((Path(a.shards_dir) / name).read_bytes())
        print(f"restored {len(list(out.glob('*_focus.npy')))} files in {time.time() - t0:.0f} s")
        return
    assert 0 not in a.offsets, "offset 0 is the best-focus input itself"
    over = {k: Path(v) for k, v in (("data_root", a.data_root), ("pairs_csv", a.pairs_csv)) if v}
    cfg = dataclasses.replace(ChallengeConfig(), **over)
    man = pd.read_csv(a.manifest)
    tl = man[man.kind == "transmitted"][["study", "image_id", "channel", "z", "filename"]].copy()
    tl["study_"], tl["filename_"] = tl.study.astype(int), tl.filename
    tl = tl.set_index(["study", "filename"])
    assert tl.index.is_unique, "manifest has duplicate (study, filename) rows"
    df = pd.concat([load_pairs(cfg, s) for s in a.splits], ignore_index=True)
    t0 = time.time()
    with ThreadPoolExecutor(a.workers) as ex:
        rows = list(ex.map(lambda r: build_one(cfg, r, tl, out, a.offsets, a.per_image, a.seed),
                           [r for _, r in df.iterrows()]))
    idx = pd.DataFrame(rows)
    idx.to_csv(out / "focus_index.csv", index=False)
    json.dump({"offsets": a.offsets, "per_image": a.per_image, "seed": a.seed, "splits": a.splits,
               "input_rule": {"p_low": float(cfg.p_low), "p_high": float(cfg.p_high), "clip": True}},
              open(out / "focus_info.json", "w"), indent=2)
    files = sorted(out.glob("*_focus.npy"))
    size = sum(f.stat().st_size for f in files)
    print(f"{len(idx)} images, {int((idx.k > 0).sum())} with off-focus slices, {int(idx.k.sum())} slices, "
          f"offsets used {pd.Series(' '.join(idx.offsets).split()).astype(int).value_counts().sort_index().to_dict()}, "
          f"{size / 1e9:.2f} GB, {time.time() - t0:.0f} s")
    missing = idx[idx.note != ""]
    if len(missing):
        print(f"{len(missing)} images without a manifest entry for their input, no off-focus slices")
    if a.shards_dir:
        sd = Path(a.shards_dir)
        sd.mkdir(parents=True, exist_ok=True)
        for old in sd.glob("focus_shard_*.tar"):
            old.unlink()
        for s in range(a.n_shards):
            with tarfile.open(sd / f"focus_shard_{s:02d}.tar", "w") as tar:
                for f in files[s::a.n_shards]:
                    tar.add(f, arcname=f.name)
        for name in ("focus_index.csv", "focus_info.json"):
            (sd / name).write_bytes((out / name).read_bytes())
        print(f"{a.n_shards} shards in {sd}")


if __name__ == "__main__":
    main()
