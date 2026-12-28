"""
federated_main.py -- 3-Hospital Multimodal Federated Learning Simulation.

Simulates 3 decentralized hospitals training a shared global cardiovascular
disease prediction model WITHOUT sharing raw patient data:
  - Hospital 0 (Tertiary Cardiology Center): PTB-XL Site 0 -> EHR + 1D ECG + 2D Spec
  - Hospital 1 (Regional Cardiac Clinic):    PTB-XL Sites 1+ -> EHR + 1D ECG
  - Hospital 2 (Primary Care Clinic):        cardio_train.csv -> Tabular EHR CSV only

Each federated round:
  1. Server broadcasts global weights to all 3 hospitals.
  2. Each hospital trains locally on its private dataset (raw data stays local).
  3. Server aggregates ONLY model parameter updates via Modality-Aware FedAvg
     (absent-modality hospitals never dilute ECG/spectrogram encoder weights).
  4. Server validates the global model and checkpoints the best round.

Usage
-----
    python federated_main.py
    python federated_main.py --mode hybrid_multimodal --rounds 12 --local-epochs 2
    python federated_main.py --mode ptbxl_multimodal
    python federated_main.py --mode tabular
"""
import argparse
import copy
import json
import os
import sys
from typing import Dict, List

sys.path.insert(0, os.path.abspath(os.path.dirname(__file__)))

import numpy as np
import torch
import torch.nn as nn
from torch.utils.data import DataLoader

import src.config as config
from src.data_utils import prepare_selected_data, split_client_validation_sets, training_pos_weight
from src.federated_agg import extract_modality_counts, modality_aware_fedavg
from src.model import build_model, load_checkpoint, save_checkpoint
from src.ptbxl_data import PreparedMultimodalData
from src.evaluate import (
    collect_predictions,
    evaluate_model,
    evaluate_multimodal_suite,
    evaluate_validation_macro_auc,
    find_best_threshold,
    forward_batch,
    print_report,
    save_metrics,
)
from src.visualize import (
    plot_accuracy_curve,
    plot_client_comparison,
    plot_confusion_matrix,
    plot_loss_curve,
)


def train_local(
    model: nn.Module,
    dataset,
    device: torch.device,
    local_epochs: int = config.LOCAL_EPOCHS,
    batch_size: int = config.BATCH_SIZE,
    lr: float = config.LEARNING_RATE,
    hospital_name: str = "Hospital",
    fl_round: int = 0,
    pos_weight: torch.Tensor | None = None,
) -> tuple:
    """Train a local hospital model privately and return (state_dict_cpu, counts, avg_loss)."""
    loader = DataLoader(dataset, batch_size=batch_size, shuffle=True, drop_last=False)
    optimizer = torch.optim.AdamW(
        model.parameters(), lr=lr, weight_decay=config.WEIGHT_DECAY
    )
    criterion = nn.BCEWithLogitsLoss(pos_weight=pos_weight)

    model.train()
    total_loss = 0.0
    n_batches = 0

    for _ in range(local_epochs):
        for batch in loader:
            optimizer.zero_grad()
            logits, y_batch = forward_batch(model, batch, device)
            loss = criterion(logits, y_batch)
            loss.backward()
            torch.nn.utils.clip_grad_norm_(model.parameters(), max_norm=2.0)
            optimizer.step()

            total_loss += loss.item()
            n_batches += 1

    avg_loss = total_loss / max(n_batches, 1)
    counts = extract_modality_counts(dataset)
    print(
        f"    [{hospital_name}] Round {fl_round:02d} | "
        f"local_loss={avg_loss:.4f} | samples={counts['total']:,} "
        f"(ehr={counts['ehr']:,}, ecg={counts['ecg']:,}, spec={counts['spec']:,})"
    )
    cpu_state = {k: v.detach().cpu().clone() for k, v in model.state_dict().items()}
    return cpu_state, counts, avg_loss


def main(
    mode: str | None = None,
    num_rounds: int | None = None,
    local_epochs: int | None = None,
) -> dict:
    if mode is not None:
        config.refresh_experiment_paths(mode)
    total_rounds = num_rounds if num_rounds is not None else config.NUM_ROUNDS
    epochs_per_round = local_epochs if local_epochs is not None else config.LOCAL_EPOCHS

    print("\n" + "=" * 64)
    print("  FEDERATED CARDIO -- 3-Hospital Multimodal FL Simulation")
    print("=" * 64)

    torch.manual_seed(config.SEED)
    np.random.seed(config.SEED)

    device = config.get_device()
    print(f"\n[FL] Device       : {device}")
    print(f"[FL] Clients      : {config.NUM_CLIENTS}")
    print(f"[FL] Rounds       : {total_rounds}")
    print(f"[FL] Local epochs : {epochs_per_round}")
    print(f"[FL] Batch size   : {config.BATCH_SIZE}")
    print(f"[FL] Non-IID      : {config.NON_IID}")
    print(f"[FL] Data mode    : {config.DATA_MODE}")

    prepared = prepare_selected_data()
    if isinstance(prepared, PreparedMultimodalData):
        hospital_datasets = prepared.hospital_train_datasets
        hospital_names = prepared.hospital_names
        validation_dataset = prepared.validation_combined
        validation_cohorts = prepared.validation_datasets
        test_datasets = prepared.test_datasets
        test_dataset = test_datasets["combined"]
        n_features = prepared.n_ehr_features
    else:
        raw_hospitals, test_dataset, _scaler, n_features = prepared
        hospital_datasets, validation_dataset = split_client_validation_sets(raw_hospitals)
        hospital_names = (
            ["H0 (Older >=55)", "H1 (Hypertensive)", "H2 (Balanced)"]
            if config.NON_IID and len(hospital_datasets) == 3
            else [f"Hospital {i}" for i in range(len(hospital_datasets))]
        )
        validation_cohorts = None
        test_datasets = None

    pos_weight = training_pos_weight(hospital_datasets, device)
    print(f"[FL] Validation samples: {len(validation_dataset):,}")

    global_model = build_model(n_features).to(device)
    total_params = sum(p.numel() for p in global_model.parameters())
    print(f"\n[FL] Global Model: {type(global_model).__name__} ({total_params:,} parameters)")

    os.makedirs(config.FEDERATED_DIR, exist_ok=True)
    os.makedirs(config.CHECKPOINT_DIR, exist_ok=True)

    rounds_log: List[Dict] = []
    best_validation_auc = float("-inf")
    best_round = 0
    remaining_patience = config.EARLY_STOPPING_PATIENCE
    best_ckpt = os.path.join(config.CHECKPOINT_DIR, "best_validation_model.pt")

    print("\n[FL] Starting Modality-Aware FedAvg across simulated hospitals ...\n")

    for fl_round in range(1, total_rounds + 1):
        # Mild cosine decay of local learning rate across communication rounds
        round_lr = config.LEARNING_RATE * (
            0.2 + 0.8 * 0.5 * (1.0 + np.cos(np.pi * (fl_round - 1) / max(total_rounds, 1)))
        )

        print(f"\n{'-' * 60}")
        print(f"  Round {fl_round:02d}/{total_rounds:02d}  (lr={round_lr:.5f})")
        print(f"{'-' * 60}")

        global_state = {k: v.detach().cpu().clone() for k, v in global_model.state_dict().items()}
        client_states: List[Dict[str, torch.Tensor]] = []
        client_counts: List[Dict[str, int]] = []

        for h_name, h_dataset in zip(hospital_names, hospital_datasets):
            local_model = copy.deepcopy(global_model).to(device)
            local_model.load_state_dict(global_state)

            c_state, c_counts, _ = train_local(
                model=local_model,
                dataset=h_dataset,
                device=device,
                local_epochs=epochs_per_round,
                batch_size=config.BATCH_SIZE,
                lr=float(round_lr),
                hospital_name=h_name,
                fl_round=fl_round,
                pos_weight=pos_weight,
            )
            client_states.append(c_state)
            client_counts.append(c_counts)

        # Modality-Aware FedAvg aggregation on server (raw patient data never leaves hospitals)
        aggregated_state = modality_aware_fedavg(
            client_states,
            client_counts,
            weight_power=config.FEDAVG_WEIGHT_POWER,
            fallback_state_dict=global_state,
        )
        global_model.load_state_dict(aggregated_state)

        # Server-side validation (test set remains strictly untouched)
        combined_val = evaluate_model(global_model, validation_dataset, device=device)
        if validation_cohorts:
            selection_auc, cohort_val = evaluate_validation_macro_auc(
                global_model, validation_cohorts, device=device
            )
            cohort_summary = " | ".join(
                f"{k}_auc={v['roc_auc']:.4f}" for k, v in cohort_val.items()
            )
        else:
            selection_auc = combined_val["roc_auc"]
            cohort_val = {}
            cohort_summary = f"val_auc={selection_auc:.4f}"

        round_entry = {
            "round": fl_round,
            "lr": float(round_lr),
            "selection_macro_auc": float(selection_auc),
            "validation_loss": combined_val["loss"],
            "validation_accuracy": combined_val["accuracy"],
            "validation_precision": combined_val["precision"],
            "validation_recall": combined_val["recall"],
            "validation_f1": combined_val["f1"],
            "validation_roc_auc": combined_val["roc_auc"],
            "cohort_validation": {k: v["roc_auc"] for k, v in cohort_val.items()},
            # Compatibility keys for plotting helpers
            "loss": combined_val["loss"],
            "accuracy": combined_val["accuracy"],
            "precision": combined_val["precision"],
            "recall": combined_val["recall"],
            "f1": combined_val["f1"],
            "roc_auc": combined_val["roc_auc"],
        }
        rounds_log.append(round_entry)

        print(
            f"\n  [Server] Round {fl_round:02d} | "
            f"val_acc={combined_val['accuracy']:.4f} | val_f1={combined_val['f1']:.4f} | "
            f"macro_auc={selection_auc:.4f} ({cohort_summary})"
        )

        ckpt_path = os.path.join(config.CHECKPOINT_DIR, f"round_{fl_round:02d}.pt")
        save_checkpoint(global_model, ckpt_path)

        if best_round == 0 or selection_auc > best_validation_auc:
            best_validation_auc = selection_auc
            best_round = fl_round
            remaining_patience = config.EARLY_STOPPING_PATIENCE
            save_checkpoint(global_model, best_ckpt)
        else:
            remaining_patience -= 1
            if remaining_patience == 0:
                print(
                    f"[FL] Early stopping after {config.EARLY_STOPPING_PATIENCE} rounds "
                    "without validation AUC improvement."
                )
                break

    # Persist rounds log
    rounds_log_path = os.path.join(config.FEDERATED_DIR, "rounds_log.json")
    with open(rounds_log_path, "w") as f:
        json.dump(rounds_log, f, indent=2)
    print(f"\n[FL] Rounds log saved -> {rounds_log_path}")

    # Final held-out test evaluation using best validation checkpoint
    load_checkpoint(global_model, best_ckpt)
    global_model.to(device)
    print(f"[FL] Loaded best validation checkpoint from round {best_round} -> {best_ckpt}")

    val_probs, val_labels, _ = collect_predictions(global_model, validation_dataset, device=device)
    threshold = find_best_threshold(val_labels, val_probs)
    print(f"[FL] Validation-selected F1 threshold: {threshold:.2f}")

    final_metrics = evaluate_model(global_model, test_dataset, device=device, threshold=threshold)
    final_metrics["best_validation_round"] = best_round
    final_metrics["best_validation_roc_auc"] = best_validation_auc
    print_report(final_metrics.copy(), title="Federated Global Model -- Final Held-Out Test")
    save_metrics(final_metrics, os.path.join(config.FEDERATED_DIR, "final_metrics.json"))

    if test_datasets is not None:
        suite = evaluate_multimodal_suite(
            global_model,
            test_datasets,
            device=device,
            threshold=threshold,
            title="Federated Global Model -- Cohort & Missing-Modality Test Suite",
        )
        save_metrics(suite, os.path.join(config.FEDERATED_DIR, "suite_metrics.json"))

    # Plots
    if rounds_log:
        plot_accuracy_curve(rounds_log, os.path.join(config.FEDERATED_DIR, "accuracy_curve.png"))
        plot_loss_curve(rounds_log, os.path.join(config.FEDERATED_DIR, "loss_curve.png"))
    plot_confusion_matrix(
        final_metrics["confusion_matrix"],
        os.path.join(config.FEDERATED_DIR, "confusion_matrix.png"),
        title="Federated Global Model -- Confusion Matrix",
    )

    # Per-hospital evaluation + Centralized comparison
    comparison_metrics: Dict = {}
    baseline_metrics_path = os.path.join(config.BASELINE_DIR, "metrics.json")
    if os.path.exists(baseline_metrics_path):
        with open(baseline_metrics_path) as f:
            comparison_metrics["Centralized"] = json.load(f)
        print("[FL] Centralized baseline metrics loaded for comparison.")

    local_hospital_metrics: Dict = {}
    for h_name, h_dataset in zip(hospital_names, hospital_datasets):
        # Evaluate without training-time modality dropout
        eval_ds = (
            h_dataset.with_mask(tuple(h_dataset.mask[0].tolist()), modality_dropout_prob=0.0)
            if hasattr(h_dataset, "with_mask")
            else h_dataset
        )
        h_metrics = evaluate_model(global_model, eval_ds, device=device, threshold=threshold)
        comparison_metrics[h_name] = h_metrics
        local_hospital_metrics[h_name] = h_metrics
        print(
            f"[FL] {h_name:34s} -> "
            f"acc={h_metrics['accuracy']:.4f} | f1={h_metrics['f1']:.4f} | auc={h_metrics['roc_auc']:.4f}"
        )

    save_metrics(local_hospital_metrics, os.path.join(config.FEDERATED_DIR, "local_hospital_metrics.json"))
    comparison_metrics["Federated (Global)"] = final_metrics
    plot_client_comparison(
        comparison_metrics,
        os.path.join(config.FEDERATED_DIR, "model_comparison.png"),
    )

    print("\n" + "=" * 64)
    print("  FEDERATED SUMMARY")
    print("=" * 64)
    print(f"  Federated Combined Accuracy : {final_metrics['accuracy']:.4f}")
    print(f"  Federated Combined F1-Score : {final_metrics['f1']:.4f}")
    print(f"  Federated Combined ROC-AUC  : {final_metrics['roc_auc']:.4f}")
    if "Centralized" in comparison_metrics:
        base = comparison_metrics["Centralized"]
        print(f"  Centralized ROC-AUC         : {base['roc_auc']:.4f}")
        print(f"  ROC-AUC gap (FL - Central)  : {final_metrics['roc_auc'] - base['roc_auc']:+.4f}")
    print(f"\n[FL] All outputs saved to: {config.FEDERATED_DIR}")
    print("=" * 64 + "\n")
    return final_metrics


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description="3-Hospital Multimodal Federated Learning.")
    parser.add_argument("--mode", type=str, default=None, help="Override config.DATA_MODE")
    parser.add_argument("--rounds", type=int, default=None, help="Override NUM_ROUNDS")
    parser.add_argument("--local-epochs", type=int, default=None, help="Override LOCAL_EPOCHS")
    args = parser.parse_args()
    main(mode=args.mode, num_rounds=args.rounds, local_epochs=args.local_epochs)
