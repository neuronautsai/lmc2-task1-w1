"""Build the Grand Challenge model tarball and test it end to end on real validation images before a submission.

build: copies the given checkpoints under distinct names, writes postprocess.json (and members.json if given) and packs
       them into one .tar.gz, the file uploaded as the algorithm model on Grand Challenge.
check: unpacks the tarball into a fresh folder, copies the first N validation transmitted-light OME-TIFFs into the
       container input layout, runs inference.py on them exactly as the container does (same environment variables),
       and checks every output: present, same shape as the input, uint8. It reports the wall time per case (model
       loading included) and the official-style scores of the written uint8 files against the raw targets, so a wrong
       channel order or a broken file shows up before the upload.

Usage (Colab, from the repo folder):
  python mock_check.py build --checkpoint A.pt B.pt C.pt --names smp_r34_s42.pt smp_r34_s123.pt smp_r34_s456.pt \
      --postprocess '{"Mitochondria": {"gamma": 1.25}}' --out MODEL.tar.gz
  python mock_check.py check --tarball MODEL.tar.gz --work /content/mock_check --tta 8 --pairs-csv PAIRS --n 8
"""
import argparse
import hashlib
import json
import os
import shutil
import subprocess
import sys
import tarfile
import tempfile
import time
from pathlib import Path

import numpy as np
import pandas as pd
import tifffile

from config import ORGANELLES, ChallengeConfig
from official_metrics import official_metrics


def sha256(path):
    h = hashlib.sha256()
    with open(path, "rb") as f:
        for block in iter(lambda: f.read(1 << 20), b""):
            h.update(block)
    return h.hexdigest()


def build(a):
    if len(a.names) != len(a.checkpoint):
        raise SystemExit("--names needs one name per checkpoint")
    stage = Path(tempfile.mkdtemp(prefix="mock_model_"))
    for src, name in zip(a.checkpoint, a.names):
        shutil.copy(src, stage / name)
    if a.postprocess:
        from postprocess import check_plan
        json.dump(check_plan(json.loads(a.postprocess)), open(stage / "postprocess.json", "w"), indent=2)
    if a.members:
        json.dump(json.loads(a.members), open(stage / "members.json", "w"), indent=2)
    with tarfile.open(a.out, "w:gz") as t:
        for f in sorted(stage.iterdir()):
            t.add(f, arcname=f.name)
    with tarfile.open(a.out) as t:
        print("tarball", a.out, f"{Path(a.out).stat().st_size / 1e6:.1f} MB")
        for m in t.getmembers():
            print(f"  {m.name}  {m.size / 1e6:.1f} MB")
    print("sha256", sha256(a.out))
    for src, name in zip(a.checkpoint, a.names):
        print(f"  {name} <- {src}  sha256 {sha256(stage / name)[:16]}")
    shutil.rmtree(stage)


def check(a):
    cfg = ChallengeConfig()
    data_root = Path(a.data_root) if a.data_root else cfg.data_root
    work = Path(a.work)
    shutil.rmtree(work, ignore_errors=True)
    model_dir, in_dir, out_root = work / "model", work / "input" / "images" / "organelles-transmitted-light-ome-tiff", work / "output"
    model_dir.mkdir(parents=True)
    in_dir.mkdir(parents=True)
    with tarfile.open(a.tarball) as t:
        t.extractall(model_dir, filter="data")
    print("model folder:", sorted(p.name for p in model_dir.iterdir()))

    df = pd.read_csv(a.pairs_csv)
    df = df[(df.split == "val") & ~df.excluded]
    df = df[df[[f"{o}_obs" for o in ORGANELLES]].to_numpy().any(axis=1)].head(a.n)
    rows = {}
    for _, r in df.iterrows():
        name = f"s{int(r.study):02d}_{int(r.image_id):05d}.ome.tiff"
        shutil.copy(data_root / f"Study_{int(r.study):02d}" / r.in_file, in_dir / name)
        rows[name] = r
    shapes = {n: np.squeeze(tifffile.imread(in_dir / n)).shape for n in rows}
    print(f"{len(rows)} inputs, largest {max(shapes.values(), key=lambda s: s[0] * s[1])}")

    env = {**os.environ, "LMC2_INPUT": str(work / "input"), "LMC2_OUTPUT": str(out_root),
           "LMC2_MODEL_DIR": str(model_dir), "LMC2_TTA": str(a.tta), "LMC2_OUTPUT_MODE": "uint8"}
    t0 = time.time()
    subprocess.run([sys.executable, "inference.py"], check=True, env=env)
    wall = time.time() - t0
    print(f"inference.py wall time {wall:.1f} s for {len(rows)} cases, {wall / len(rows):.1f} s per case "
          f"(model loading included, TTA {a.tta})")

    problems, scores = [], []
    for name, r in rows.items():
        for o in ORGANELLES:
            f = out_root / "images" / f"{o.lower()}-fluorescence-ome-tiff" / name
            if not f.exists():
                problems.append(f"missing {f}")
                continue
            arr = np.squeeze(tifffile.imread(f))
            if arr.shape != shapes[name] or arr.dtype != np.uint8:
                problems.append(f"{name} {o}: {arr.shape} {arr.dtype}, input {shapes[name]}")
                continue
            if bool(r[f"{o}_obs"]):
                gt = np.squeeze(tifffile.imread(data_root / f"Study_{int(r.study):02d}" / r[f"{o}_file"]))
                s = official_metrics(gt.astype(np.float32), arr.astype(np.float32))
                scores.append({"organelle": o, **s})
    if scores:
        t = pd.DataFrame(scores).groupby("organelle")[["off_ssim_dr1", "off_pcc"]].agg(["mean", "count"])
        print("official-style scores of the written uint8 files:")
        print(t.reindex([o for o in ORGANELLES if o in t.index]).round(4).to_string())
    print("PROBLEMS:\n" + "\n".join(problems) if problems else "no file problems")
    if problems:
        sys.exit(1)


def main():
    ap = argparse.ArgumentParser()
    sub = ap.add_subparsers(dest="cmd", required=True)
    b = sub.add_parser("build")
    b.add_argument("--checkpoint", nargs="+", required=True)
    b.add_argument("--names", nargs="+", required=True)
    b.add_argument("--postprocess", default=None, help="JSON string, same format as postprocess.json")
    b.add_argument("--members", default=None, help="JSON string, same format as members.json")
    b.add_argument("--out", required=True)
    c = sub.add_parser("check")
    c.add_argument("--tarball", required=True)
    c.add_argument("--work", required=True)
    c.add_argument("--tta", type=int, default=8)
    c.add_argument("--pairs-csv", required=True)
    c.add_argument("--data-root", default=None)
    c.add_argument("--n", type=int, default=8)
    a = ap.parse_args()
    build(a) if a.cmd == "build" else check(a)


if __name__ == "__main__":
    main()
