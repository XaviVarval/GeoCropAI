"""Create a compact, reproducible figure of the research hemp pilot."""

from __future__ import annotations

import json
from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np
from matplotlib.lines import Line2D
from matplotlib.patches import Patch


ROOT = Path(__file__).resolve().parents[2]
RESULTS = ROOT / "experiments/spectral/audit-results"
OUTPUT = ROOT / "docs/research/figures/hemp_pilot_results_2026-12-15.png"


def metrics(path: str, model: str) -> dict:
    report = json.loads((RESULTS / path).read_text(encoding="utf-8"))
    return report["models"][model]


def main() -> None:
    comparisons = [
        ("2023 spatial CV", "eurocrops_be3_2023_spatial_cv_v1.json"),
        ("2023 train → 2022 test", "eurocrops_be3_2023_train_2022_test_v1.json"),
        ("2022+23 train → 2021 test", "eurocrops_be3_2022_2023_train_2021_test_v1.json"),
        ("be3 train → be2 test", "eurocrops_be3_models_test_be2_2023_v1.json"),
        ("Belgium train → Czechia test", "eurocrops_be3_models_test_cz_2023_v1.json"),
        ("Belgium train → Slovenia test", "eurocrops_be3_models_test_si_2023_v1.json"),
    ]
    models = ["random_forest", "xgboost"]
    colors = {"random_forest": "#1f77b4", "xgboost": "#e28e2c"}
    fig, axes = plt.subplots(1, 2, figsize=(13.5, 5.4))
    fig.subplots_adjust(left=.22, right=.98, top=.77, bottom=.22, wspace=.62)
    positions = np.arange(len(comparisons))
    height = .34
    for offset, model in zip((-height / 2, height / 2), models, strict=True):
        auc, ap, recall, fpr = [], [], [], []
        for _, path in comparisons:
            item = metrics(path, model)
            auc.append(item["roc_auc"])
            ap.append(item["average_precision"])
            cm = item["threshold_0_5"]
            recall.append(cm["tp"] / (cm["tp"] + cm["fn"]))
            fpr.append(cm["fp"] / (cm["fp"] + cm["tn"]))
        axes[0].barh(positions + offset, auc, height=height, color=colors[model], alpha=.93,
                     label=f"{model.replace('_', ' ').title()} · AUC")
        axes[0].scatter(ap, positions + offset, marker="D", color="#222222", s=27,
                        label=f"{model.replace('_', ' ').title()} · AP" if offset < 0 else "_nolegend_")
        for i, val in enumerate(auc):
            axes[0].text(val + .012, positions[i] + offset, f"{val:.2f}", va="center", fontsize=8)
        axes[1].barh(positions + offset, recall, height=height, color=colors[model], alpha=.93,
                     label=f"{model.replace('_', ' ').title()} · Recall")
        for i, (rec, false_positive_rate) in enumerate(zip(recall, fpr, strict=True)):
            axes[1].text(rec + .015, positions[i] + offset,
                         f"{rec:.0%} recall · {false_positive_rate:.0%} FPR", va="center", fontsize=8)
    for ax in axes:
        ax.set_yticks(positions, [name for name, _ in comparisons])
        ax.invert_yaxis()
        ax.grid(axis="x", alpha=.2)
        ax.set_axisbelow(True)
    axes[0].set_xlim(0, 1.02)
    axes[0].set_xlabel("AUC ROC (bar); average precision (black diamond)")
    axes[0].set_title("Ranking across validation settings")
    axes[1].set_xlim(0, 1.15)
    axes[1].set_xlabel("Recall at fixed threshold 0.5")
    axes[1].set_title("Positive detection and false positive rate")
    fig.legend(handles=[
        Patch(facecolor=colors["random_forest"], label="Random Forest"),
        Patch(facecolor=colors["xgboost"], label="XGBoost"),
        Line2D([0], [0], marker="D", linestyle="none", color="#222222", label="Average precision"),
    ], loc="upper center", bbox_to_anchor=(.61, .92), ncol=3, fontsize=9, frameon=False)
    fig.suptitle("EuroCropsV2 hemp pilot · Sentinel-2 seven-band model", fontsize=14, y=.98)
    fig.text(.5, .04,
             "Administrative hemp labels; external tests in Belgium, Czechia and Slovenia. Research proxy, not a validated medicinal-Cannabis detector.",
             ha="center", fontsize=9)
    OUTPUT.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(OUTPUT, dpi=180, bbox_inches="tight")
    plt.close(fig)
    print(OUTPUT)


if __name__ == "__main__":
    main()
