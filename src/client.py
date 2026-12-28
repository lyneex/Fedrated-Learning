"""
src/client.py -- Flower Federated Learning Client.

Each FlowerClient represents one simulated hospital node. It trains only on
its private local dataset and communicates only model parameters + aggregate
modality sample counts to the aggregation server.
"""
import os
import sys
sys.path.insert(0, os.path.abspath(os.path.join(os.path.dirname(__file__), "..")))

from typing import Dict, Optional, Tuple

import torch
import torch.nn as nn
from torch.utils.data import DataLoader, Dataset

import flwr as fl
from flwr.common import NDArrays, Scalar

import src.config as app_config
from src.evaluate import evaluate_model, forward_batch
from src.federated_agg import extract_modality_counts
from src.model import build_model, get_parameters, set_parameters


class FlowerClient(fl.client.NumPyClient):
    """A Flower federated learning client representing one hospital node."""

    def __init__(
        self,
        cid: str,
        n_features: int,
        train_dataset: Dataset,
        val_dataset: Optional[Dataset] = None,
    ):
        self.cid = cid
        self.n_features = n_features
        self.train_dataset = train_dataset
        self.val_dataset = val_dataset if val_dataset is not None else train_dataset
        self.device = app_config.get_device()
        self.model = build_model(n_features).to(self.device)
        self.criterion = nn.BCEWithLogitsLoss()

    def get_parameters(self, config: Dict[str, Scalar]) -> NDArrays:
        return get_parameters(self.model)

    def fit(
        self,
        parameters: NDArrays,
        config: Dict[str, Scalar],
    ) -> Tuple[NDArrays, int, Dict[str, Scalar]]:
        set_parameters(self.model, parameters)

        local_epochs = int(config.get("local_epochs", app_config.LOCAL_EPOCHS))
        batch_size = int(config.get("batch_size", app_config.BATCH_SIZE))
        lr = float(config.get("lr", app_config.LEARNING_RATE))
        fl_round = int(config.get("round", 0))

        loader = DataLoader(self.train_dataset, batch_size=batch_size, shuffle=True, drop_last=False)
        optimizer = torch.optim.AdamW(
            self.model.parameters(), lr=lr, weight_decay=app_config.WEIGHT_DECAY
        )

        self.model.train()
        total_loss = 0.0
        n_batches = 0

        for _ in range(local_epochs):
            for batch in loader:
                optimizer.zero_grad()
                logits, y_batch = forward_batch(self.model, batch, self.device)
                loss = self.criterion(logits, y_batch)
                loss.backward()
                torch.nn.utils.clip_grad_norm_(self.model.parameters(), max_norm=2.0)
                optimizer.step()
                total_loss += loss.item()
                n_batches += 1

        avg_loss = total_loss / max(n_batches, 1)
        counts = extract_modality_counts(self.train_dataset)
        print(
            f"    [Hospital {self.cid}] Round {fl_round:02d} | "
            f"local_loss={avg_loss:.4f} | samples={counts['total']:,}"
        )
        return (
            get_parameters(self.model),
            counts["total"],
            {
                "loss": float(avg_loss),
                "n_ehr": int(counts["ehr"]),
                "n_ecg": int(counts["ecg"]),
                "n_spec": int(counts["spec"]),
            },
        )

    def evaluate(
        self,
        parameters: NDArrays,
        config: Dict[str, Scalar],
    ) -> Tuple[float, int, Dict[str, Scalar]]:
        set_parameters(self.model, parameters)
        metrics = evaluate_model(self.model, self.val_dataset, device=self.device)
        return (
            float(metrics["loss"]),
            len(self.val_dataset),
            {
                "accuracy": float(metrics["accuracy"]),
                "f1": float(metrics["f1"]),
                "roc_auc": float(metrics["roc_auc"]),
            },
        )
