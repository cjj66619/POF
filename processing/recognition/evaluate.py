# -*- coding: utf-8 -*-
"""Metrics + reporting for the 6-class gait-phase classifier.

macro-F1, per-phase F1, and a confusion-matrix figure. Imported by train.py and
also runnable standalone on saved predictions.
"""
import os
import numpy as np
from sklearn.metrics import f1_score, classification_report, confusion_matrix

from dataset import PHASE_NAMES, N_CLASSES


def macro_f1(y_true, y_pred):
    return f1_score(y_true, y_pred, labels=list(range(N_CLASSES)),
                    average="macro", zero_division=0)


def per_phase_f1(y_true, y_pred):
    f1 = f1_score(y_true, y_pred, labels=list(range(N_CLASSES)),
                  average=None, zero_division=0)
    return {PHASE_NAMES[i]: float(f1[i]) for i in range(N_CLASSES)}


def plot_confusion(y_true, y_pred, title, out_path):
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    cm = confusion_matrix(y_true, y_pred, labels=list(range(N_CLASSES)))
    cmn = cm.astype(float) / np.clip(cm.sum(1, keepdims=True), 1, None)
    fig, ax = plt.subplots(figsize=(5.5, 4.8))
    im = ax.imshow(cmn, cmap="Blues", vmin=0, vmax=1)
    ax.set_xticks(range(N_CLASSES)); ax.set_xticklabels(PHASE_NAMES, rotation=45, ha="right")
    ax.set_yticks(range(N_CLASSES)); ax.set_yticklabels(PHASE_NAMES)
    ax.set_xlabel("Predicted"); ax.set_ylabel("True"); ax.set_title(title)
    for i in range(N_CLASSES):
        for j in range(N_CLASSES):
            ax.text(j, i, f"{cmn[i, j]:.2f}", ha="center", va="center",
                    color="white" if cmn[i, j] > 0.5 else "black", fontsize=8)
    fig.colorbar(im, fraction=0.046, pad=0.04)
    fig.tight_layout()
    os.makedirs(os.path.dirname(out_path), exist_ok=True)
    fig.savefig(out_path, dpi=150)
    plt.close(fig)
    return out_path


def report(y_true, y_pred, title="model", save_dir=None):
    print("\n==== %s ====" % title)
    print("macro-F1 : %.3f" % macro_f1(y_true, y_pred))
    print("per-phase F1:")
    for k, v in per_phase_f1(y_true, y_pred).items():
        print(f"    {k:5s}: {v:.3f}")
    print(classification_report(y_true, y_pred, labels=list(range(N_CLASSES)),
                                target_names=PHASE_NAMES, zero_division=0))
    if save_dir:
        path = plot_confusion(y_true, y_pred, title,
                              os.path.join(save_dir, f"confusion_{title.split()[0]}.png"))
        print(f"confusion matrix saved -> {path}")
