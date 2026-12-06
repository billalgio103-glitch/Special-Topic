"""Training, held-out evaluation and analysis figures, drawn only from data/model outputs."""
import argparse
import json
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
from safetensors.numpy import load_file

from download import ROOT
from figures import save_figure

SOURCES = ("emps", "hrtem", "cobalt")
NAMES = {"emps": "EMPS", "hrtem": "HRTEM", "cobalt": "Co3O4"}
COLORS = {"emps": "#1f77b4", "hrtem": "#ff7f0e", "cobalt": "#2ca02c"}
LABELS = {"unet": "U-Net", "dummy": "Negative control (dummy)", "positive_control": "Positive control (noisy truth)"}


def training_curve(results, out):
    history = results["history"]
    epochs = [h["epoch"] for h in history]
    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(9, 3.4))
    ax1.plot(epochs, [h["train_loss"] for h in history], "o-", label="train")
    if all("val_loss" in h for h in history):
        ax1.plot(epochs, [h["val_loss"] for h in history], "o-", label="validation")
    ax1.set(xlabel="epoch", ylabel="BCE + soft Dice loss", title="Loss")
    ax1.legend()
    val_auc = [(h["epoch"], h["val_auc"]) for h in history if h.get("val_auc") is not None]
    if val_auc:
        ax2.plot(*zip(*val_auc), "o-", color="tab:green")
        ax2.axvline(results["best_epoch"], color="gray", ls="--", lw=1, label=f"selected epoch {results['best_epoch']}")
        ax2.legend()
    ax2.set(xlabel="epoch", ylabel="pixel ROC AUC", title=f"Validation fold {results['config']['val_fold']}")
    fig.tight_layout()
    save_figure(fig, out / "training_curve.png", 150)
    plt.close(fig)


def roc(results, out):
    fig, ax = plt.subplots(figsize=(4.6, 4.4))
    for name, label in LABELS.items():
        m = results["test"][name]
        ax.plot(m["roc"]["fpr"], m["roc"]["tpr"], label=f"{label}: AUC {m['auc']:.3f}")
    ax.plot([0, 1], [0, 1], color="lightgray", lw=1)
    ax.set(xlabel="false positive rate", ylabel="true positive rate", title="Held-out test pixels",
           xlim=(0, 1), ylim=(0, 1), aspect="equal")
    ax.legend(fontsize=7, loc="lower right")
    fig.tight_layout()
    save_figure(fig, out / "roc.png", 150)
    plt.close(fig)


def examples(model_dir, out):
    ex = load_file(model_dir / "examples.safetensors")
    n = len(ex["images"])
    fig, axes = plt.subplots(max(n, 1), 3, figsize=(6.6, 2.2 * max(n, 1)), squeeze=False)
    for i in range(n):
        for ax, image, title in zip(axes[i], (ex["images"][i, 0], ex["masks"][i, 0], ex["probs"][i, 0]),
                                    ("input", "true mask", "predicted probability")):
            ax.imshow(image, cmap="gray", vmin=0 if title != "input" else None, vmax=1 if title != "input" else None)
            ax.set_title(f"{NAMES[SOURCES[ex['source'][i]]]}: {title}" if title == "input" else title, fontsize=8)
            ax.axis("off")
    fig.tight_layout()
    save_figure(fig, out / "examples.png", 120)
    plt.close(fig)


def confusion_matrices(analysis, out):
    panels = [s for s in SOURCES if s in analysis["confusion"]] + ["pooled"]
    fig, axes = plt.subplots(1, len(panels), figsize=(3.1 * len(panels), 3.0), squeeze=False)
    for ax, key in zip(axes[0], panels):
        c = analysis["confusion"][key]
        counts = np.array([[c["tn"], c["fp"]], [c["fn"], c["tp"]]], dtype=float)
        rates = counts / np.maximum(counts.sum(axis=1, keepdims=True), 1)
        ax.imshow(rates, cmap="Blues", vmin=0, vmax=1)
        for (i, j), rate in np.ndenumerate(rates):
            ax.text(j, i, f"{100 * rate:.1f}%\n{int(counts[i, j]):,}", ha="center", va="center", fontsize=8,
                    color="white" if rate > 0.6 else "black")
        ax.set(xticks=[0, 1], yticks=[0, 1], xticklabels=["background", "particle"],
               yticklabels=["background", "particle"], xlabel="predicted", ylabel="true",
               title=NAMES.get(key, "All test pixels"))
    fig.suptitle(f"Held-out test pixels, threshold {analysis['threshold']} (rows sum to 100%)", fontsize=9)
    fig.tight_layout()
    save_figure(fig, out / "confusion.png", 150)
    plt.close(fig)


def pred_vs_actual(analysis, out):
    fig, ax = plt.subplots(figsize=(4.6, 4.4))
    for source in SOURCES:
        rows = [r for r in analysis["per_image"] if r["source"] == source]
        if not rows:
            continue
        stats = analysis["pred_vs_actual"].get(source) or {}
        r2 = stats.get("r2")
        ax.scatter([r["true_fraction"] for r in rows], [r["predicted_fraction"] for r in rows], s=14, alpha=0.75,
                   color=COLORS[source], label=f"{NAMES[source]} (n={len(rows)}" + (f", R² {r2:.2f})" if r2 is not None else ")"))
    top = max([1e-3] + [max(r["true_fraction"], r["predicted_fraction"]) for r in analysis["per_image"]]) * 1.05
    ax.plot([0, top], [0, top], color="gray", lw=1, ls="--", label="perfect agreement")
    ax.set(xlabel="true foreground fraction", ylabel="predicted foreground fraction", xlim=(0, top), ylim=(0, top),
           aspect="equal", title="Per held-out image")
    ax.legend(fontsize=7, loc="upper left")
    fig.tight_layout()
    save_figure(fig, out / "pred_vs_actual.png", 150)
    plt.close(fig)


def pairplot(analysis, out):
    keys = list(analysis["feature_labels"])
    labels = [analysis["feature_labels"][k] for k in keys]
    rows = analysis["features"]
    n = len(keys)
    fig, axes = plt.subplots(n, n, figsize=(1.8 * n, 1.8 * n))
    for i, ky in enumerate(keys):
        for j, kx in enumerate(keys):
            ax = axes[i, j]
            if j > i:
                ax.axis("off")
                continue
            for source in SOURCES:
                pts = [(r[kx], r[ky]) for r in rows if r["source"] == source and r[kx] is not None and r[ky] is not None]
                if not pts:
                    continue
                xs, ys = zip(*pts)
                if i == j:
                    ax.hist(xs, bins=20, histtype="step", color=COLORS[source], density=True)
                else:
                    ax.scatter(xs, ys, s=3, alpha=0.4, color=COLORS[source], rasterized=True)
            ax.tick_params(labelsize=6)
            if i == n - 1:
                ax.set_xlabel(labels[j], fontsize=7)
            else:
                ax.set_xticklabels([])
            if j == 0 and i > 0:
                ax.set_ylabel(labels[i], fontsize=7)
            elif j > 0:
                ax.set_yticklabels([])
    handles = [plt.Line2D([], [], marker="o", ls="", color=COLORS[s], label=f"{NAMES[s]} ({sum(r['source'] == s for r in rows)})")
               for s in SOURCES if any(r["source"] == s for r in rows)]
    fig.legend(handles=handles, loc="upper right", fontsize=9, title="source (images)")
    fig.suptitle("Per-image descriptors of every database image", x=0.35, y=0.98)
    fig.tight_layout(rect=(0, 0, 1, 0.97))
    save_figure(fig, out / "pairplot.png", 130)
    plt.close(fig)


def umap_plot(analysis, out):
    points = analysis["embedding"]["points"]
    fig, axes = plt.subplots(1, 2, figsize=(9, 4.2))
    if points:
        for source in SOURCES:
            pts = [p for p in points if p["source"] == source]
            if pts:
                axes[0].scatter([p["x"] for p in pts], [p["y"] for p in pts], s=6, alpha=0.7, color=COLORS[source],
                                label=NAMES[source])
        for part, color in (("fit", "#9e9e9e"), ("validation", "#7b1fa2"), ("test", "#d32f2f")):
            pts = [p for p in points if p["partition"] == part]
            if pts:
                axes[1].scatter([p["x"] for p in pts], [p["y"] for p in pts], s=6 if part == "fit" else 12,
                                alpha=0.6, color=color, label=part)
    s = analysis["embedding"]["silhouette_by_source"]
    axes[0].set_title("Coloured by source" + (f" (silhouette {s:.2f})" if s is not None else ""))
    axes[1].set_title("Coloured by partition")
    for ax in axes:
        ax.set(xlabel="UMAP 1", ylabel="UMAP 2", xticks=[], yticks=[])
        if points:
            ax.legend(fontsize=7, markerscale=2)
    fig.suptitle("U-Net bottleneck features of every image", fontsize=10)
    fig.tight_layout()
    save_figure(fig, out / "umap.png", 150)
    plt.close(fig)


def shap_plot(analysis, out):
    s = analysis["shap"]
    fig, ax = plt.subplots(figsize=(6.2, 3.6))
    if "skipped" in s:
        ax.text(0.5, 0.5, f"SHAP analysis skipped:\n{s['skipped']}", ha="center", va="center")
        ax.axis("off")
    else:
        values, feats = np.array(s["values"]), np.array(s["feature_values"])
        rng = np.random.default_rng(5937)
        k = len(s["features"])
        for i in range(k):
            v, f = values[:, i], feats[:, i]
            span = f.max() - f.min()
            colour = (f - f.min()) / span if span > 0 else np.full_like(f, 0.5)
            y = k - 1 - i + rng.uniform(-0.25, 0.25, len(v))
            points = ax.scatter(v, y, c=colour, cmap="coolwarm", vmin=0, vmax=1, s=10, alpha=0.8)
        ax.axvline(0, color="gray", lw=0.8)
        ax.set_yticks(range(k))
        ax.set_yticklabels([f"{name}  ({m:.3f})" for name, m in zip(s["features"], s["mean_abs_shap"])][::-1], fontsize=7)
        ax.set_xlabel("SHAP value: change in predicted per-image Dice")
        ax.set_title(f"What drives per-image Dice on held-out images (n={s['n']}, grouped CV R² {s['cv_r2']:.2f})",
                     fontsize=8)
        bar = fig.colorbar(points, ax=ax, ticks=[0, 1], pad=0.01)
        bar.ax.set_yticklabels(["low", "high"], fontsize=7)
        bar.set_label("feature value", fontsize=7)
    fig.tight_layout()
    save_figure(fig, out / "shap.png", 150)
    plt.close(fig)


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--data-dir", type=Path, default=ROOT / "data")
    args = p.parse_args()
    model_dir = args.data_dir / "model"
    out = model_dir / "figures"
    out.mkdir(parents=True, exist_ok=True)
    results = json.loads((model_dir / "results.json").read_text())
    analysis = json.loads((model_dir / "analysis.json").read_text())
    training_curve(results, out)
    roc(results, out)
    examples(model_dir, out)
    confusion_matrices(analysis, out)
    pred_vs_actual(analysis, out)
    pairplot(analysis, out)
    umap_plot(analysis, out)
    shap_plot(analysis, out)
    print(f"Wrote figures to {out}")


if __name__ == "__main__":
    main()
