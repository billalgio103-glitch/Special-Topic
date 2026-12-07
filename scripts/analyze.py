"""Held-out error analysis and data exploration for the report.

Reads data/particles.db, data/inputs/*.safetensors and the trained
data/model/model.safetensors, and writes data/model/analysis.json:

confusion       test-pixel confusion counts at threshold 0.5, per source and pooled
per_image       each test image: true and predicted foreground fraction, Dice
pred_vs_actual  per-source R^2, Pearson r and mean absolute error of those fractions
features        per-image descriptors of every DB image (exploratory pairplot)
embedding       UMAP of the U-Net bottleneck features of every image, and the
                silhouette score of those features by source
shap            gradient-boosted model of per-image test Dice from the descriptors:
                grouped cross-validated R^2 and exact TreeSHAP values

The held-out images are only scored here; nothing is fitted to them except the
descriptive SHAP model, whose purpose is to explain where the U-Net fails.
"""
from __future__ import annotations

import argparse
import json
import math
from pathlib import Path
import sqlite3

import numpy as np
from safetensors import safe_open
from safetensors.torch import load_file
import torch

from download import ROOT
from atomic_files import write_text
from model import UNet, confusion, dice

SEED = 5937
THRESHOLD = 0.5
SOURCES = ("emps", "hrtem", "cobalt")
# (key, axis label). Diameters are rescaled to the 256 x 256 model input, because
# that, not the native pixel size, is what the network sees.
FEATURES = (
    ("foreground_fraction", "foreground fraction"),
    ("log_objects", "log10(1 + objects)"),
    ("log_diameter_model", "log10(1 + mean diameter, model px)"),
    ("border_fraction", "objects touching border"),
    ("log_pixels", "log10(native pixels)"),
)


def clean(value):
    """JSON-safe: NaN/inf -> None, numpy scalars -> Python, floats rounded."""
    if isinstance(value, dict):
        return {k: clean(v) for k, v in value.items()}
    if isinstance(value, (list, tuple)):
        return [clean(v) for v in value]
    if isinstance(value, (np.integer,)):
        return int(value)
    if isinstance(value, (float, np.floating)):
        value = float(value)
        return round(value, 6) if math.isfinite(value) else None
    return value


def read(path):
    with safe_open(path, framework="pt") as f:
        meta = json.loads(f.metadata()["etl"])
    return load_file(path), meta


def image_features(con, size):
    """Descriptors of every DB image, keyed by image_id."""
    rows = con.execute(
        "SELECT i.image_id, i.source_id, i.split, i.group_id, i.width, i.height, i.foreground_pixels, "
        "i.object_count, AVG(o.equivalent_diameter_px) AS mean_diameter, AVG(o.touches_border) AS border "
        "FROM images i LEFT JOIN objects o USING(image_id) GROUP BY i.image_id ORDER BY i.image_id")
    out = {}
    for (image_id, source, split, group, w, h, fg, n_obj, diameter, border) in rows:
        scale = size / math.sqrt(w * h)
        out[image_id] = {
            "image_id": image_id, "source": source, "split": split, "group": group,
            "foreground_fraction": fg / (w * h),
            "log_objects": math.log10(1 + n_obj),
            "log_diameter_model": math.log10(1 + (diameter or 0.0) * scale),
            "border_fraction": border if border is not None else 0.0,
            "log_pixels": math.log10(w * h),
        }
    return out


def fraction_agreement(true, pred):
    """R^2 of pred as an estimate of true (identity line), Pearson r, MAE."""
    true, pred = np.asarray(true, float), np.asarray(pred, float)
    if true.size < 2:
        return None
    ss_tot = float(((true - true.mean()) ** 2).sum())
    r2 = 1 - float(((true - pred) ** 2).sum()) / ss_tot if ss_tot > 0 else None
    r = float(np.corrcoef(true, pred)[0, 1]) if true.std() > 0 and pred.std() > 0 else None
    return {"n": int(true.size), "r2": r2, "pearson_r": r, "mae": float(np.abs(true - pred).mean())}


@torch.no_grad()
def run_model(model, images, batch_size=16):
    """Return (probabilities, embeddings) for a stack of images."""
    model.eval()
    probs, feats = [], []
    for i in range(0, len(images), batch_size):
        x = images[i:i + batch_size]
        probs.append(torch.sigmoid(model(x)))
        feats.append(model.embed(x))
    if not probs:
        return torch.zeros((0, *images.shape[1:])), torch.zeros((0, 0))
    return torch.cat(probs), torch.cat(feats)


def embedding(features, sources, partitions):
    from sklearn.metrics import silhouette_score
    from sklearn.preprocessing import StandardScaler
    import umap

    x = StandardScaler().fit_transform(features)
    result = {"method": "UMAP (n_neighbors 15, min_dist 0.1) of standardized bottleneck features",
              "dimensions": int(features.shape[1]), "silhouette_by_source": None, "points": []}
    present = sorted(set(sources))
    if len(present) > 1 and all(sources.count(s) > 1 for s in present):
        result["silhouette_by_source"] = float(silhouette_score(x, sources))
    if len(x) < 5:
        return result
    coords = umap.UMAP(n_neighbors=min(15, len(x) - 1), min_dist=0.1, random_state=SEED).fit_transform(x)
    result["points"] = [{"x": float(a), "y": float(b), "source": s, "partition": p}
                        for (a, b), s, p in zip(coords, sources, partitions)]
    return result


def shap_analysis(rows):
    """Explain per-image test Dice with image descriptors (TreeSHAP, exact)."""
    from sklearn.ensemble import GradientBoostingRegressor
    from sklearn.model_selection import GroupKFold, cross_val_predict
    import shap

    rows = [r for r in rows if r["dice"] is not None]
    groups = [r["group"] for r in rows]
    if len(rows) < 20 or len(set(groups)) < 3:
        return {"skipped": f"too few scored test images ({len(rows)}) or groups ({len(set(groups))})"}
    keys = [k for k, _ in FEATURES]
    labels = [label for _, label in FEATURES]
    if len({r["source"] for r in rows}) > 1:
        keys, labels = keys + ["is_hrtem"], labels + ["source is HRTEM"]
    x = np.array([[r[k] if k != "is_hrtem" else float(r["source"] == "hrtem") for k in keys] for r in rows])
    y = np.array([r["dice"] for r in rows])
    model = GradientBoostingRegressor(n_estimators=150, max_depth=2, learning_rate=0.05, random_state=SEED)
    folds = GroupKFold(n_splits=min(5, len(set(groups))))
    cv_pred = cross_val_predict(model, x, y, groups=groups, cv=folds)
    cv_r2 = 1 - float(((y - cv_pred) ** 2).sum()) / float(((y - y.mean()) ** 2).sum())
    model.fit(x, y)
    explainer = shap.TreeExplainer(model)
    values = np.asarray(explainer.shap_values(x))
    order = np.argsort(-np.abs(values).mean(axis=0))
    return {
        "target": "per-image U-Net Dice at threshold 0.5 (held-out test images)",
        "model": "GradientBoostingRegressor(n_estimators=150, max_depth=2, learning_rate=0.05)",
        "n": len(rows), "groups": len(set(groups)), "cv_folds": folds.get_n_splits(),
        "cv_r2": cv_r2, "base_value": float(np.ravel(explainer.expected_value)[0]),
        "features": [labels[i] for i in order],
        "mean_abs_shap": [float(np.abs(values[:, i]).mean()) for i in order],
        "values": values[:, order].tolist(), "feature_values": x[:, order].tolist(),
    }


def analyze(data_dir, out_dir):
    torch.manual_seed(SEED)
    torch.use_deterministic_algorithms(True)
    results = json.loads((out_dir / "results.json").read_text())
    train_t, train_meta = read(data_dir / "inputs" / "train.safetensors")
    test_t, test_meta = read(data_dir / "inputs" / "eval.safetensors")
    model = UNet(results["config"]["width"])
    model.load_state_dict(load_file(out_dir / "model.safetensors"))
    con = sqlite3.connect(f"file:{(data_dir / 'particles.db').resolve()}?mode=ro", uri=True)
    features = image_features(con, train_meta["size"])
    con.close()

    p_test, e_test = run_model(model, test_t["images"])
    _, e_train = run_model(model, train_t["images"])
    p_test, labels = p_test.numpy(), test_t["masks"].numpy().astype(bool)
    binary = p_test >= THRESHOLD
    test_sources = [SOURCES[i] for i in test_t["source"].tolist()]

    confusion_counts = {"pooled": confusion(binary, labels)}
    for source in SOURCES:
        rows = np.array([s == source for s in test_sources])
        if rows.any():
            confusion_counts[source] = confusion(binary[rows], labels[rows])

    per_image = []
    for i, image_id in enumerate(test_meta["image_ids"]):
        per_image.append(dict(features[image_id], true_fraction=float(labels[i].mean()),
                              predicted_fraction=float(binary[i].mean()), mean_probability=float(p_test[i].mean()),
                              dice=dice(binary[i], labels[i])))
    agreement = {"pooled": fraction_agreement([r["true_fraction"] for r in per_image],
                                              [r["predicted_fraction"] for r in per_image])}
    for source in SOURCES:
        rows = [r for r in per_image if r["source"] == source]
        if rows:
            agreement[source] = fraction_agreement([r["true_fraction"] for r in rows],
                                                   [r["predicted_fraction"] for r in rows])
    dices = [r["dice"] for r in per_image if r["dice"] is not None]

    val_fold = results["config"]["val_fold"]
    partitions = ["validation" if f == val_fold else "fit" for f in train_t["fold"].tolist()] + ["test"] * len(e_test)
    sources = [SOURCES[i] for i in train_t["source"].tolist()] + test_sources
    embed = embedding(torch.cat([e_train, e_test]).numpy(), sources, partitions)

    analysis = {
        "threshold": THRESHOLD,
        "confusion": confusion_counts,
        "per_image": per_image,
        "per_image_dice": {"n": len(dices), "mean": float(np.mean(dices)) if dices else None,
                           "median": float(np.median(dices)) if dices else None},
        "pred_vs_actual": agreement,
        "feature_labels": dict(FEATURES),
        "features": list(features.values()),
        "embedding": embed,
        "shap": shap_analysis(per_image),
    }
    write_text(out_dir / "analysis.json", json.dumps(clean(analysis), indent=1) + "\n")
    summary = {"confusion_pooled": confusion_counts["pooled"], "pred_vs_actual": agreement,
               "per_image_dice": analysis["per_image_dice"], "silhouette": embed["silhouette_by_source"],
               "shap_cv_r2": analysis["shap"].get("cv_r2")}
    print(json.dumps(clean(summary), indent=1), flush=True)
    return analysis


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--data-dir", type=Path, default=ROOT / "data")
    p.add_argument("--out-dir", type=Path)
    a = p.parse_args()
    analyze(a.data_dir, a.out_dir or a.data_dir / "model")


if __name__ == "__main__":
    main()
