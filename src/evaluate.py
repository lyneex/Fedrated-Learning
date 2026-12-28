"""
src/evaluate.py -- Evaluation metrics for single-modality and multimodal CVD models.

Automatically supports:
  - 2-tuple batches: (X, y)                       -> CardioMLP / ImageClassifier
  - 4-tuple batches: (x_ehr, x_ecg, mask, y)      -> CardioMultimodalNet
  - 5-tuple batches: (x_ehr, x_vit, x_img, m, y)  -> legacy MultimodalFusionModel
"""
import os
import sys
import json
sys.path.insert(0, os.path.abspath(os.path.join(os.path.dirname(__file__), "..")))

from typing import Dict, Any, Tuple

import numpy as np
import torch
from torch.utils.data import Dataset, DataLoader
from sklearn.metrics import (
    accuracy_score, precision_score, recall_score,
    f1_score, roc_auc_score, confusion_matrix,
)

import src.config as config


def forward_batch(
    model: torch.nn.Module,
    batch,
    device: torch.device | str,
) -> Tuple[torch.Tensor, torch.Tensor]:
    """Run a forward pass for 2-tuple, 4-tuple, or 5-tuple batches.

    Returns `(logits, y_batch)` on `device`.
    """
    n = len(batch)
    if n == 4:
        x_ehr, x_ecg, mask, y_batch = [b.to(device) for b in batch]
        logits = model(x_ehr, x_ecg, mask)
        return logits, y_batch
    if n == 5:
        x_ehr, x_vit, x_img, mask, y_batch = [b.to(device) for b in batch]
        logits = model(x_ehr, x_vit, x_img, mask)
        return logits, y_batch
    if n == 2:
        x_batch = batch[0].to(device)
        y_batch = batch[1].to(device)
        logits = model(x_batch)
        return logits, y_batch
    raise ValueError(f"Unsupported batch tuple length: {n}")


def collect_predictions(
    model: torch.nn.Module,
    dataset: Dataset,
    batch_size: int = 256,
    device: str | torch.device = "cpu",
) -> Tuple[np.ndarray, np.ndarray, float]:
    """Return probabilities, integer labels, and mean unweighted BCE loss."""
    model.eval()
    model.to(device)

    loader = DataLoader(dataset, batch_size=batch_size, shuffle=False)
    criterion = torch.nn.BCEWithLogitsLoss()

    all_logits: list = []
    all_labels: list = []
    total_loss = 0.0
    total_samples = 0

    with torch.no_grad():
        for batch in loader:
            logits, y_batch = forward_batch(model, batch, device)
            loss = criterion(logits, y_batch)

            bs = len(y_batch)
            total_loss += loss.item() * bs
            total_samples += bs

            all_logits.append(logits.detach().cpu().numpy())
            all_labels.append(y_batch.detach().cpu().numpy())

    logits_np = np.concatenate(all_logits)
    labels_np = np.concatenate(all_labels).astype(int)

    probs = 1.0 / (1.0 + np.exp(-np.clip(logits_np, -40.0, 40.0)))
    return probs, labels_np, total_loss / max(total_samples, 1)


def find_best_threshold(labels: np.ndarray, probabilities: np.ndarray) -> float:
    """Choose the validation threshold that maximizes binary F1 score."""
    thresholds = np.arange(
        config.THRESHOLD_START,
        config.THRESHOLD_STOP + config.THRESHOLD_STEP / 2,
        config.THRESHOLD_STEP,
    )
    scores = [
        f1_score(labels, probabilities >= threshold, zero_division=0)
        for threshold in thresholds
    ]
    return float(thresholds[int(np.argmax(scores))])


def metrics_from_predictions(
    probabilities: np.ndarray,
    labels: np.ndarray,
    loss: float,
    threshold: float = 0.5,
) -> Dict[str, Any]:
    """Calculate binary metrics for probabilities at a fixed threshold."""
    preds = (probabilities >= threshold).astype(int)
    try:
        auc = float(roc_auc_score(labels, probabilities))
    except ValueError:
        auc = float("nan")

    return {
        "loss": float(loss),
        "accuracy": float(accuracy_score(labels, preds)),
        "precision": float(precision_score(labels, preds, zero_division=0)),
        "recall": float(recall_score(labels, preds, zero_division=0)),
        "f1": float(f1_score(labels, preds, zero_division=0)),
        "roc_auc": auc,
        "threshold": float(threshold),
        "n_samples": int(len(labels)),
        "confusion_matrix": confusion_matrix(labels, preds, labels=[0, 1]).tolist(),
    }


def evaluate_model(
    model: torch.nn.Module,
    dataset: Dataset,
    batch_size: int = 256,
    device: str | torch.device = "cpu",
    threshold: float = 0.5,
) -> Dict[str, Any]:
    """Evaluate a model using a fixed decision threshold."""
    probabilities, labels, loss = collect_predictions(model, dataset, batch_size, device)
    return metrics_from_predictions(probabilities, labels, loss, threshold)


def evaluate_validation_macro_auc(
    model: torch.nn.Module,
    validation_datasets: Dict[str, Dataset],
    device: str | torch.device = "cpu",
) -> Tuple[float, Dict[str, Dict[str, Any]]]:
    """Evaluate each validation cohort and return equal-weighted macro ROC-AUC.

    Prevents a larger tabular-only validation split from drowning out the
    smaller cardiac ECG validation split during model selection.
    """
    per_cohort: Dict[str, Dict[str, Any]] = {}
    aucs = []
    for name, ds in validation_datasets.items():
        m = evaluate_model(model, ds, device=device)
        per_cohort[name] = m
        if np.isfinite(m["roc_auc"]):
            aucs.append(m["roc_auc"])
    macro_auc = float(np.mean(aucs)) if aucs else float("nan")
    return macro_auc, per_cohort


def evaluate_multimodal_suite(
    model: torch.nn.Module,
    test_datasets: Dict[str, Dataset],
    device: str | torch.device = "cpu",
    threshold: float = 0.5,
    title: str = "Multimodal Held-Out Test Suite",
) -> Dict[str, Dict[str, Any]]:
    """Evaluate a model across combined, per-cohort, and missing-modality test sets."""
    results: Dict[str, Dict[str, Any]] = {}
    sep = "=" * 78
    print(f"\n{sep}")
    print(f"  {title} (threshold={threshold:.2f})")
    print(sep)
    print(f"  {'Scenario':22s} | {'N':>6s} | {'Acc':>7s} | {'Prec':>7s} | {'Rec':>7s} | {'F1':>7s} | {'AUC':>7s}")
    print("  " + "-" * 74)
    for name, ds in test_datasets.items():
        m = evaluate_model(model, ds, device=device, threshold=threshold)
        results[name] = m
        print(
            f"  {name:22s} | {m['n_samples']:6d} | "
            f"{m['accuracy']:7.4f} | {m['precision']:7.4f} | "
            f"{m['recall']:7.4f} | {m['f1']:7.4f} | {m['roc_auc']:7.4f}"
        )
    print(sep + "\n")
    return results


def print_report(metrics: Dict[str, Any], title: str = "Evaluation Report") -> None:
    """Pretty-print a metrics dict to the console."""
    cm = metrics.get("confusion_matrix", None)
    sep = "=" * 52
    print(f"\n{sep}")
    print(f"  {title}")
    print(sep)
    print(f"  Loss       : {metrics['loss']:.4f}")
    print(f"  Accuracy   : {metrics['accuracy']:.4f}  ({metrics['accuracy']*100:.2f}%)")
    print(f"  Precision  : {metrics['precision']:.4f}")
    print(f"  Recall     : {metrics['recall']:.4f}")
    print(f"  F1-Score   : {metrics['f1']:.4f}")
    print(f"  ROC-AUC    : {metrics['roc_auc']:.4f}")
    print(f"  Threshold  : {metrics.get('threshold', 0.5):.2f}")
    if cm is not None:
        print("  Confusion Matrix (rows=Actual, cols=Predicted):")
        print("               Pred 0    Pred 1")
        print(f"    Actual 0   {cm[0][0]:>6,}    {cm[0][1]:>6,}  (TN / FP)")
        print(f"    Actual 1   {cm[1][0]:>6,}    {cm[1][1]:>6,}  (FN / TP)")
    print(sep + "\n")


def save_metrics(metrics: Dict[str, Any], path: str) -> None:
    """Persist metrics as a JSON file."""
    os.makedirs(os.path.dirname(path), exist_ok=True)
    with open(path, "w") as f:
        json.dump(metrics, f, indent=2)
    print(f"[Eval] Metrics saved -> {path}")
