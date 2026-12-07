"""GPU (torch, float64) versions of the metric functions, for speed. Same inputs, same outputs as the CPU originals:
  official_metrics_gpu(gt_raw, pred, organelle)  ->  official_metrics.official_metrics
  lmc_metrics_gpu(organelle, gt_raw, pred)        ->  official_metrics.lmc_metrics (the organizers' evaluator)
  score_image_gpu(pred, target, observed)         ->  evaluate.score_image

Why: on a Colab T4 (2 CPU cores) the CPU metrics take about a minute per held-out image (four SSIMs of a 2048 x 2048
image per variant and organelle), which made the held-out scoring and the post-processing sweep of #333 take hours.

How each piece matches the CPU code:
- percentiles: numpy's default "linear" method, with numpy's virtual index and its two-sided interpolation;
- SSIM: skimage.metrics.structural_similarity defaults (7 x 7 uniform window, sample covariance 49/48, K1 0.01,
  K2 0.03, mean over the image cropped by 3 px). The cropped region only uses windows inside the image, so the
  border mode does not matter and a valid convolution gives the same values;
- PCC: scipy.stats.pearsonr (NaN for a constant input, clipped to [-1, 1]), 0 for NaN in the organizers' evaluator;
- distances: sklearn euclidean_distances (squared-norm expansion, clipped at 0) and cosine_distances (row-normalized
  dot product, clipped to [0, 2], absolute value) as the organizers' evaluator calls them.
The results agree with the CPU functions to floating-point rounding. verify_gpu_metrics.py checks this on real images
and must pass before the GPU path is used for reported numbers.
"""
import numpy as np
import torch
import torch.nn.functional as F

from config import ORGANELLES
from official_metrics import LMC_KEYS, P_MAX, P_MIN, X_COLUMNS

DEV = torch.device("cuda" if torch.cuda.is_available() else "cpu")
F64 = torch.float64


def _t(a):
    return torch.as_tensor(np.ascontiguousarray(a)).to(device=DEV, dtype=F64)


def _percentile(sorted_flat, q):
    """numpy.percentile(x, q) with the default linear method, from the sorted flattened values."""
    n = sorted_flat.numel()
    qq = q / 100.0
    v = n * qq + (1 + qq * (1 - 1 - 1)) - 1  # numpy: n*q + (alpha + q*(1 - alpha - beta)) - 1, alpha = beta = 1
    v = min(max(v, 0.0), n - 1.0)
    lo = int(np.floor(v))
    hi = min(lo + 1, n - 1)
    g = v - lo
    a, b = sorted_flat[lo], sorted_flat[hi]
    d = b - a
    return b - d * (1 - g) if g >= 0.5 else a + d * g


def _normalize(x):
    """percentile_normalization of official_metrics.py and of the organizers' evaluator (identical for float64)."""
    s = torch.sort(x.flatten()).values
    low, high = _percentile(s, P_MIN), _percentile(s, P_MAX)
    if bool(low == high):
        return x
    return (x - low) / (high - low)


def _ssim(g, p, data_range):
    r = float(data_range)
    c1, c2 = (0.01 * r) ** 2, (0.03 * r) ** 2
    x = torch.stack([g, p, g * g, p * p, g * p])[:, None]
    k = torch.full((1, 1, 7, 7), 1.0 / 49.0, device=DEV, dtype=F64)
    m = F.conv2d(x, k)[:, 0]
    ux, uy, uxx, uyy, uxy = m
    cov = 49.0 / 48.0
    vx, vy, vxy = cov * (uxx - ux * ux), cov * (uyy - uy * uy), cov * (uxy - ux * uy)
    a1, a2 = 2 * ux * uy + c1, 2 * vxy + c2
    b1, b2 = ux ** 2 + uy ** 2 + c1, vx + vy + c2
    return float(((a1 * a2) / (b1 * b2)).mean())


def _pearson(x, y):
    x, y = x.flatten(), y.flatten()
    if bool((x == x[0]).all()) or bool((y == y[0]).all()):
        return float("nan")
    xm, ym = x - x.mean(), y - y.mean()
    xm, ym = xm / xm.abs().max(), ym / ym.abs().max()
    r = torch.dot(xm / torch.linalg.norm(xm), ym / torch.linalg.norm(ym))
    return float(torch.clamp(r, -1.0, 1.0))


def _lmc_from_normalized(organelle, g, p):
    pcc = _pearson(g, p)
    rng = max(float(p.max() - p.min()), float(g.max() - g.min()))
    out = {"lmc_pcc": 0.0 if np.isnan(pcc) else pcc, "lmc_ssim": _ssim(g, p, rng),
           "lmc_mae": np.nan, "lmc_euc": np.nan, "lmc_cos": np.nan}
    # the evaluator's distance formulas for every organelle (x_*), and as lmc_* where the evaluator computes them
    gf, pf = g.flatten(), p.flatten()
    d2 = -2.0 * torch.dot(gf, pf) + torch.dot(gf, gf) + torch.dot(pf, pf)
    ng, np_ = torch.linalg.norm(gf), torch.linalg.norm(pf)
    ng = ng if bool(ng != 0) else torch.ones_like(ng)
    np_ = np_ if bool(np_ != 0) else torch.ones_like(np_)
    cos = 1.0 - torch.dot(gf / ng, pf / np_)
    x = {"x_mae": float((gf - pf).abs().mean()), "x_euc": float(torch.sqrt(torch.clamp(d2, min=0.0))),
         "x_cos": float(torch.clamp(cos, 0.0, 2.0).abs())}
    out.update(x)
    if any(k in str(organelle).lower() for k in ["nucleus", "mitochondria"]):
        out.update({"lmc_mae": x["x_mae"], "lmc_euc": x["x_euc"], "lmc_cos": x["x_cos"]})
    return out


def lmc_metrics_gpu(organelle, gt_raw, pred):
    g, p = _normalize(_t(gt_raw)), _normalize(_t(pred))
    assert g.shape == p.shape, f"shape mismatch {tuple(g.shape)} vs {tuple(p.shape)}"
    return _lmc_from_normalized(organelle, g, p)


def official_metrics_gpu(gt_raw, pred, organelle=None):
    g, p = _normalize(_t(gt_raw)), _normalize(_t(pred))
    assert g.shape == p.shape, f"shape mismatch {tuple(g.shape)} vs {tuple(p.shape)}"
    gf, pf = g.flatten(), p.flatten()
    const = bool(gf.min() == gf.max()) or bool(pf.min() == pf.max())
    pcc = np.nan if const else _pearson(gf, pf)
    joint = max(float(g.max()), float(p.max())) - min(float(g.min()), float(p.min()))
    ng, npr = float(torch.linalg.norm(gf)), float(torch.linalg.norm(pf))
    cos = np.nan if (ng == 0 or npr == 0) else 1.0 - float(torch.dot(gf, pf)) / (ng * npr)
    out = {"off_pcc": pcc, "off_ssim_dr1": _ssim(g, p, 1.0),
           "off_ssim_drjoint": _ssim(g, p, joint) if joint > 0 else np.nan,
           "off_mae": float((gf - pf).abs().mean()), "off_cos": cos, "off_euc": float(torch.linalg.norm(gf - pf))}
    if organelle:
        out.update(_lmc_from_normalized(organelle, g, p))
    else:
        out.update({c: np.nan for c in (*LMC_KEYS.values(), *X_COLUMNS)})
    return out


def score_image_gpu(pred, target, observed):
    rows = []
    for k, organelle in enumerate(ORGANELLES):
        if not bool(observed[k]):
            continue
        p = torch.clamp(_t(np.asarray(pred[k], dtype=np.float64)), 0.0, 1.0)
        t = _t(np.asarray(target[k], dtype=np.float64))
        ssim = _ssim(t, p, 1.0)
        const = bool(p.max() == p.min()) or bool(t.max() == t.min())
        pcc = np.nan if const else _pearson(t, p)
        rows.append({"organelle": organelle, "ssim": ssim, "pcc": pcc})
    return rows
