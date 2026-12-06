from os.path import isfile
from pathlib import Path
import os
import numpy as np
from scipy.stats import pearsonr
from skimage.metrics import structural_similarity as ssim
from sklearn.metrics import mean_absolute_error
from sklearn.metrics.pairwise import cosine_distances, euclidean_distances
import pandas as pd


def percentile_normalization(image, pmin=2, pmax=99.8, axis=None):
    '''
    Compute a percentile normalization for the given image.

    Parameters:
    - image (array): array of the image file.
    - pmin  (int or float): the minimal percentage for the percentiles to compute.
                            Values must be between 0 and 100 inclusive.
    - pmax  (int or float): the maximal percentage for the percentiles to compute.
                            Values must be between 0 and 100 inclusive.
    - axis : Axis or axes along which the percentiles are computed.
             The default (=None) is to compute it along a flattened version of the array.
    - dtype (dtype): type of the wanted percentiles (uint16 by default)

    Returns:
    Normalized image (np.ndarray): An array containing the normalized image.
    '''

    if not (np.isscalar(pmin) and np.isscalar(pmax) and 0 <= pmin < pmax <= 100 ):
        raise ValueError("Invalid values for pmin and pmax")

    low_p = np.percentile(image, pmin, axis=axis, keepdims=True)
    high_p = np.percentile(image, pmax, axis=axis, keepdims=True)

    if low_p == high_p:
        img_norm = image
        print(f"Same min {low_p} and high {high_p}, image may be empty")
    else:
        img_norm = (image - low_p) / (high_p - low_p)

    return img_norm


def get_img_metrics(organelle, img_gt, img_pred):
    '''
    Calculate image metrics for a given organelle.

    Parameters:
    - organelle (str): The type of organelle.
    - img_gt (np.ndarray): Ground truth image.
    - img_pred (np.ndarray): Predicted image.

    Returns:
    Dict[str, float]: Dictionary containing calculated metrics
    for the wanted organelle.
    '''

    metrics_results = {}

    if img_gt is None:
        print("Image GT is None")
        return metrics_results

    if img_pred is None:
        raise ValueError("ERROR None prediction image")

    if img_gt.shape != img_pred.shape:  # NOT SAME SHAPE
        print(f"{organelle} : ERROR SHAPES are not equal ! GT shape = {img_gt.shape} and Pred shape = {img_pred.shape}")
        raise ValueError(f"ERROR GT and predictions shapes are not equal ! \n \
                           GT shape = {img_gt.shape} and Pred shape = {img_pred.shape}")

    # perform percentile normalization
    try:
        img_gt = percentile_normalization(img_gt)
    except Exception as e:
        print(" --> ERROR NORMALIZATION GT ")
        print(e)
        return metrics_results

    try:
        img_pred = percentile_normalization(img_pred)
    except Exception as e:
        print(" --> ERROR NORMALIZATION PRED ")
        print(e)
        return metrics_results

    PCC, _ = pearsonr(img_gt.ravel(), img_pred.ravel() )

    SSIM = ssim(img_gt,
                img_pred,
                data_range=np.maximum(img_pred.max() - img_pred.min(),
                                      img_gt.max() - img_gt.min()))

    metrics_results['PCC'] = 0 if np.isnan(PCC) else PCC
    metrics_results['SSIM'] = SSIM

    if any(x in organelle for x in ["nucleus", "mitochondria"]):

        MAE = mean_absolute_error(img_gt, img_pred)
        e_dist = euclidean_distances(img_gt.ravel().reshape(1, -1),
                                     img_pred.ravel().reshape(1, -1))[0, 0]
        c_dist = np.abs(cosine_distances(img_gt.ravel().reshape(1, -1),
                                         img_pred.ravel().reshape(1, -1))[0, 0])

        metrics_results['MAE'] = MAE
        metrics_results['E_dist'] = e_dist
        metrics_results['C_dist'] = c_dist

    print(metrics_results)
    return metrics_results
