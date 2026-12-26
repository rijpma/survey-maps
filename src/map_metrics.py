"""Binary segmentation and settlement-specific validation metrics."""

import numpy as np
from scipy import ndimage
from scipy.sparse import csr_matrix
from scipy.sparse.csgraph import maximum_bipartite_matching
from scipy.spatial.distance import cdist


def scores(tp, predicted, actual, prefix=""):
    return {
        prefix + "precision": tp / max(predicted, 1),
        prefix + "recall": tp / max(actual, 1),
        prefix + "f1": 2 * tp / max(predicted + actual, 1),
    }


def centres(mask):
    # Ignore tiny specks for detections only. The smallest annotated component
    # in the pilot is 13 native pixels; keep pixel metrics unfiltered.
    labels, _ = ndimage.label(mask, structure=np.ones((3, 3)))
    ids = np.flatnonzero(np.bincount(labels.ravel())[1:] >= 8) + 1
    return ndimage.center_of_mass(mask, labels, ids) if ids.size else []


def hut_metrics(predictions, labels):
    matches = predicted = actual = 0
    tile_matches = predicted_tiles = actual_tiles = 0
    for prediction, label in zip(predictions, labels):
        p, t = centres(prediction), centres(label)
        predicted += len(p)
        actual += len(t)
        predicted_tiles += bool(p)
        actual_tiles += bool(t)
        if p and t:
            tile_matches += 1
            # Roughly half a typical symbol width, in original tile pixels.
            edges = csr_matrix(cdist(p, t) <= 6)
            matches += int(np.count_nonzero(maximum_bipartite_matching(edges) >= 0))
    return {
        **scores(matches, predicted, actual, "hut_"),
        **scores(tile_matches, predicted_tiles, actual_tiles, "tile_"),
    }


def segmentation_metrics(predictions, labels, target, *, latitudes=None):
    predictions = np.asarray(predictions, dtype=bool)
    labels = np.asarray(labels, dtype=bool)
    tp = np.count_nonzero(predictions & labels)
    predicted = np.count_nonzero(predictions)
    actual = np.count_nonzero(labels)
    tn = labels.size - predicted - actual + tp
    iou = tp / max(predicted + actual - tp, 1)
    bg_iou = tn / max(labels.size - tp, 1)
    metrics = {
        **scores(tp, predicted, actual),
        "mean_accuracy": (tp / max(actual, 1) + tn / max(labels.size - actual, 1)) / 2,
        "mean_iou": (iou + bg_iou) / 2,
        "iou_object": iou,
        "iou_background": bg_iou,
    }
    if target == "built-up-area":
        # Sum absolute errors *before* pooling. False area on a null tile counts,
        # and overestimation cannot cancel underestimation on another tile.
        # Web Mercator ground area per pixel scales as cos(latitude)^2 at
        # fixed zoom. Use one scale per small tile, not projected square metres.
        if latitudes is None or len(latitudes) != len(labels):
            raise ValueError("Expected one latitude per BUA tile")
        weights = np.cos(np.deg2rad(latitudes)) ** 2
        annotated = labels.sum(axis=(1, 2)) * weights
        delta = predictions.sum(axis=(1, 2)) * weights - annotated
        total = annotated.sum()
        if total == 0:
            raise ValueError(
                "Cannot estimate relative area error without positive labels"
            )
        metrics["area_error"] = float(np.abs(delta).sum() / total)
        metrics["area_bias"] = float(delta.sum() / total)
    elif target == "huts":
        metrics.update(hut_metrics(predictions, labels))
    return metrics
