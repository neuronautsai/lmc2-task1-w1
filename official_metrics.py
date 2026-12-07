"""Official-style metric proxy for LMC2 (not official scores).

Follows what the organizers stated in the forum topic "Evaluation metrics and normalization" (read on 8 November 2026):
ground truth and prediction are each percentile normalized on their own, in float, with pmin 2 and pmax 99.8,
(image - p_low) / (p_high - p_low), no clipping and no uint16 cast. A constant image (p_low == p_high) is returned unchanged.
Metrics named there: PCC, SSIM, MAE, cosine distance, Euclidean distance, all computed per image and organelle.

Not published, so these are assumptions and are labelled as such in the output columns:
- SSIM data_range, window, K1, K2. Two data_range variants are reported: 1.0 (ssim_dr1) and the joint range of the
  normalized ground truth and prediction (ssim_drjoint). Window and K1/K2 are the skimage defaults.
- Exact definitions of MAE, cosine distance and Euclidean distance. Used here: mean absolute difference, 1 minus cosine
  similarity of the flattened images, and the L2 norm of the difference of the flattened images.
The ground truth must be the raw image. Scoring an already clipped and rescaled target would not match the official input.

lmc_* columns (#333 review of 6 December, item 1): the evaluator in the organizers' public repository, copied verbatim into
lmc_official_metrics.py from Codeberg FranceBioImaging/LightMyCellsChallenge, 01_organisation/evaluation/metrics.py
(last commit touching the file 6e248785a5, read on 6 December 2026, byte-identical, sha256 a46d6744666c7138...).
evaluate.py of the same folder has the same two functions up to whitespace and comments. Differences from the
off_* columns: SSIM data_range is max(pred range, gt range) of the normalized images, an undefined PCC is 0, and MAE,
Euclidean and cosine distance exist for Nucleus and Mitochondria only (NaN here for Tubulin and Actin).
"""
import numpy as np
from scipy.stats import pearsonr
from skimage.metrics import structural_similarity

P_MIN, P_MAX = 2.0, 99.8
METRIC_COLUMNS = ("off_pcc", "off_ssim_dr1", "off_ssim_drjoint", "off_mae", "off_cos", "off_euc",
                  "lmc_ssim", "lmc_pcc", "lmc_mae", "lmc_euc", "lmc_cos")
LMC_KEYS = {"SSIM": "lmc_ssim", "PCC": "lmc_pcc", "MAE": "lmc_mae", "E_dist": "lmc_euc", "C_dist": "lmc_cos"}
# x_*: the evaluator's MAE, Euclidean and cosine distance formulas applied to every organelle. The organizers wrote on
# the forum (topic "Evaluation metrics and normalization") that this year the 5 metrics are used for all organelles,
# while their public evaluator computes the three distances for Nucleus and Mitochondria only. For those two organelles
# x_* equals lmc_*. decision_score.py --cells 20 uses them for Tubulin and Actin.
X_COLUMNS = ("x_mae", "x_euc", "x_cos")


def _silent(*args, **kwargs):
    pass


def lmc_metrics(organelle, gt_raw, pred):
    """The organizers' get_img_metrics (lmc_official_metrics.py), its prints silenced. organelle: any case, for
    example "Nucleus". Returns the lmc_* columns, NaN where the evaluator returns nothing, and the x_* columns."""
    import lmc_official_metrics as lmc
    from sklearn.metrics import mean_absolute_error
    from sklearn.metrics.pairwise import cosine_distances, euclidean_distances
    lmc.print = _silent  # module-level name shadows the builtin inside the evaluator, thread-safe unlike redirect_stdout
    gt_raw, pred = np.asarray(gt_raw), np.asarray(pred)
    res = lmc.get_img_metrics(str(organelle).lower(), gt_raw, pred)
    out = {col: float(res[k]) if k in res else np.nan for k, col in LMC_KEYS.items()}
    g, p = lmc.percentile_normalization(gt_raw), lmc.percentile_normalization(pred)
    g1, p1 = g.ravel().reshape(1, -1), p.ravel().reshape(1, -1)
    out.update({"x_mae": float(mean_absolute_error(g, p)), "x_euc": float(euclidean_distances(g1, p1)[0, 0]),
                "x_cos": float(np.abs(cosine_distances(g1, p1)[0, 0]))})
    return out


def percentile_normalization(image, pmin=P_MIN, pmax=P_MAX):
    image = np.asarray(image, dtype=np.float64)
    low, high = np.percentile(image, [pmin, pmax])
    if low == high:
        return image
    return (image - low) / (high - low)


def official_metrics(gt_raw, pred, organelle=None):
    """gt_raw, pred: 2D arrays of the same shape. Returns a dict of the metrics above (NaN where undefined).
    The lmc_* columns need the organelle name and are NaN without it."""
    gt_raw, pred = np.asarray(gt_raw), np.asarray(pred)
    assert gt_raw.shape == pred.shape, f"shape mismatch {gt_raw.shape} vs {pred.shape}"
    g, p = percentile_normalization(gt_raw), percentile_normalization(pred)
    gf, pf = g.ravel(), p.ravel()
    pcc = np.nan if (gf.min() == gf.max() or pf.min() == pf.max()) else pearsonr(gf, pf)[0]
    joint = max(g.max(), p.max()) - min(g.min(), p.min())
    ssim_dr1 = structural_similarity(g, p, data_range=1.0)
    ssim_drjoint = structural_similarity(g, p, data_range=joint) if joint > 0 else np.nan
    ng, npred = np.linalg.norm(gf), np.linalg.norm(pf)
    cos = np.nan if (ng == 0 or npred == 0) else 1.0 - float(gf @ pf) / (ng * npred)
    out = {"off_pcc": pcc, "off_ssim_dr1": ssim_dr1, "off_ssim_drjoint": ssim_drjoint,
           "off_mae": float(np.abs(gf - pf).mean()), "off_cos": cos, "off_euc": float(np.linalg.norm(gf - pf))}
    out.update(lmc_metrics(organelle, gt_raw, pred) if organelle
               else {c: np.nan for c in (*LMC_KEYS.values(), *X_COLUMNS)})
    return out
