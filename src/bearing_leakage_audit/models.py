"""
Phase 2 & 3 Model Suite (Strictly No BiLSTM):
1. Shallow Envelope Baselines:
   - Env-RF (RandomForestClassifier)
   - Env-XGBoost (XGBClassifier)
2. Deep 1D Time-Series Architectures (PyTorch with CUDA AMP & OOM Auto-Scaling):
   - 1D-CNN
   - WDCNN (Zhang et al., 2017, doi:10.3390/s17020425)
   - ResNet-1D
Includes atomic epoch-level and run-level checkpointing for full resume capability.
"""
from __future__ import annotations
import os
import json
import time
import math
from pathlib import Path
from typing import Dict, Any, Tuple, Optional

import numpy as np
import torch
import torch.nn as nn


def _replace_with_retry(src: Path, dst: Path, attempts: int = 20, delay: float = 0.5) -> None:
    """os.replace can fail transiently on Windows when an antivirus/indexer holds the file; retry briefly."""
    for k in range(attempts):
        try:
            src.replace(dst)
            return
        except PermissionError:
            if k == attempts - 1:
                raise
            time.sleep(delay)
from torch.utils.data import TensorDataset, DataLoader
from sklearn.ensemble import RandomForestClassifier
from xgboost import XGBClassifier


def set_all_seeds(seed: int):
    np.random.seed(seed)
    torch.manual_seed(seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(seed)
        torch.backends.cudnn.deterministic = True
        torch.backends.cudnn.benchmark = False


class Standard1DCNN(nn.Module):
    """4-stage 1D Convolutional Neural Network with Global Average Pooling."""
    def __init__(self, num_classes: int = 3, width_mult: float = 1.0, dropout: float = 0.0):
        super().__init__()
        c1 = max(8, int(round(32 * width_mult)))
        c2 = max(16, int(round(64 * width_mult)))
        c3 = max(32, int(round(128 * width_mult)))
        c4 = max(32, int(round(128 * width_mult)))
        self.features = nn.Sequential(
            nn.Conv1d(1, c1, kernel_size=7, stride=2, padding=3, bias=False),
            nn.BatchNorm1d(c1),
            nn.ReLU(inplace=True),
            nn.MaxPool1d(kernel_size=2, stride=2),

            nn.Conv1d(c1, c2, kernel_size=5, stride=2, padding=2, bias=False),
            nn.BatchNorm1d(c2),
            nn.ReLU(inplace=True),
            nn.MaxPool1d(kernel_size=2, stride=2),

            nn.Conv1d(c2, c3, kernel_size=3, stride=1, padding=1, bias=False),
            nn.BatchNorm1d(c3),
            nn.ReLU(inplace=True),
            nn.MaxPool1d(kernel_size=2, stride=2),

            nn.Conv1d(c3, c4, kernel_size=3, stride=1, padding=1, bias=False),
            nn.BatchNorm1d(c4),
            nn.ReLU(inplace=True),
            nn.AdaptiveAvgPool1d(1),
        )
        self.drop = nn.Dropout(p=dropout) if dropout > 0.0 else nn.Identity()
        self.classifier = nn.Linear(c4, num_classes)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        if x.ndim == 2:
            x = x.unsqueeze(1)
        feat = self.drop(self.features(x).squeeze(-1))
        return self.classifier(feat)


class WDCNN(nn.Module):
    """
    Wide First-Layer Kernel Deep CNN (Zhang et al., 2017, Sensors, doi:10.3390/s17020425).
    Takes 1x2048 raw time-series input.
    """
    def __init__(self, num_classes: int = 3, width_mult: float = 1.0, dropout: float = 0.0):
        super().__init__()
        c1 = max(8, int(round(16 * width_mult)))
        c2 = max(16, int(round(32 * width_mult)))
        c3 = max(32, int(round(64 * width_mult)))
        c4 = max(32, int(round(64 * width_mult)))
        c5 = max(32, int(round(64 * width_mult)))
        h_dim = max(32, int(round(100 * width_mult)))
        self.features = nn.Sequential(
            # Layer 1: Wide kernel 64, stride 16 -> length 2048 -> 128
            nn.Conv1d(1, c1, kernel_size=64, stride=16, padding=24, bias=False),
            nn.BatchNorm1d(c1),
            nn.ReLU(inplace=True),
            nn.MaxPool1d(kernel_size=2, stride=2),  # -> 64

            # Layer 2
            nn.Conv1d(c1, c2, kernel_size=3, stride=1, padding=1, bias=False),
            nn.BatchNorm1d(c2),
            nn.ReLU(inplace=True),
            nn.MaxPool1d(kernel_size=2, stride=2),  # -> 32

            # Layer 3
            nn.Conv1d(c2, c3, kernel_size=3, stride=1, padding=1, bias=False),
            nn.BatchNorm1d(c3),
            nn.ReLU(inplace=True),
            nn.MaxPool1d(kernel_size=2, stride=2),  # -> 16

            # Layer 4
            nn.Conv1d(c3, c4, kernel_size=3, stride=1, padding=1, bias=False),
            nn.BatchNorm1d(c4),
            nn.ReLU(inplace=True),
            nn.MaxPool1d(kernel_size=2, stride=2),  # -> 8

            # Layer 5 (no padding in original WDCNN -> 8 -> 6 -> pool -> 3)
            nn.Conv1d(c4, c5, kernel_size=3, stride=1, padding=0, bias=False),
            nn.BatchNorm1d(c5),
            nn.ReLU(inplace=True),
            nn.MaxPool1d(kernel_size=2, stride=2),  # -> 3
        )
        self.head = nn.Sequential(
            nn.Flatten(),
            nn.Dropout(p=dropout) if dropout > 0.0 else nn.Identity(),
            nn.Linear(c5 * 3, h_dim),
            nn.BatchNorm1d(h_dim),
            nn.ReLU(inplace=True),
            nn.Dropout(p=dropout) if dropout > 0.0 else nn.Identity(),
            nn.Linear(h_dim, num_classes),
        )

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        if x.ndim == 2:
            x = x.unsqueeze(1)
        return self.head(self.features(x))


class BasicBlock1D(nn.Module):
    def __init__(self, in_planes: int, planes: int, stride: int = 1, dropout: float = 0.0):
        super().__init__()
        self.conv1 = nn.Conv1d(in_planes, planes, kernel_size=3, stride=stride, padding=1, bias=False)
        self.bn1 = nn.BatchNorm1d(planes)
        self.relu = nn.ReLU(inplace=True)
        self.drop = nn.Dropout(p=dropout) if dropout > 0.0 else nn.Identity()
        self.conv2 = nn.Conv1d(planes, planes, kernel_size=3, stride=1, padding=1, bias=False)
        self.bn2 = nn.BatchNorm1d(planes)
        self.shortcut = nn.Sequential()
        if stride != 1 or in_planes != planes:
            self.shortcut = nn.Sequential(
                nn.Conv1d(in_planes, planes, kernel_size=1, stride=stride, bias=False),
                nn.BatchNorm1d(planes),
            )

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        out = self.drop(self.relu(self.bn1(self.conv1(x))))
        out = self.bn2(self.conv2(out))
        out += self.shortcut(x)
        return self.relu(out)


class ResNet1D(nn.Module):
    """1D Residual Network with 4 residual stages."""
    def __init__(self, num_classes: int = 3, width_mult: float = 1.0, dropout: float = 0.0):
        super().__init__()
        c1 = max(8, int(round(32 * width_mult)))
        c2 = max(16, int(round(64 * width_mult)))
        c3 = max(32, int(round(128 * width_mult)))
        c4 = max(64, int(round(256 * width_mult)))
        self.in_planes = c1
        self.dropout = dropout
        self.stem = nn.Sequential(
            nn.Conv1d(1, c1, kernel_size=15, stride=2, padding=7, bias=False),
            nn.BatchNorm1d(c1),
            nn.ReLU(inplace=True),
            nn.MaxPool1d(kernel_size=3, stride=2, padding=1),
        )
        self.layer1 = self._make_layer(c1, num_blocks=2, stride=1)
        self.layer2 = self._make_layer(c2, num_blocks=2, stride=2)
        self.layer3 = self._make_layer(c3, num_blocks=2, stride=2)
        self.layer4 = self._make_layer(c4, num_blocks=2, stride=2)
        self.pool = nn.AdaptiveAvgPool1d(1)
        self.head_drop = nn.Dropout(p=dropout) if dropout > 0.0 else nn.Identity()
        self.fc = nn.Linear(c4, num_classes)

    def _make_layer(self, planes: int, num_blocks: int, stride: int) -> nn.Sequential:
        strides = [stride] + [1] * (num_blocks - 1)
        layers = []
        for s in strides:
            layers.append(BasicBlock1D(self.in_planes, planes, s, dropout=self.dropout))
            self.in_planes = planes
        return nn.Sequential(*layers)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        if x.ndim == 2:
            x = x.unsqueeze(1)
        out = self.stem(x)
        out = self.layer1(out)
        out = self.layer2(out)
        out = self.layer3(out)
        out = self.layer4(out)
        out = self.head_drop(self.pool(out).squeeze(-1))
        return self.fc(out)


class EnvMLP(nn.Module):
    """Post-hoc control (amendment_003.md): a neural classifier on the 168-dim order-normalized envelope features.

    Separates the contribution of the representation (envelope order spectrum + kinematic features) from that of the
    classifier family (tree ensemble vs. neural network).
    """
    def __init__(self, num_classes: int = 3, in_dim: int = 168, width_mult: float = 1.0, dropout: float = 0.2):
        super().__init__()
        h1, h2 = int(256 * width_mult), int(128 * width_mult)
        self.net = nn.Sequential(
            nn.Linear(in_dim, h1), nn.BatchNorm1d(h1), nn.ReLU(inplace=True), nn.Dropout(dropout),
            nn.Linear(h1, h2), nn.BatchNorm1d(h2), nn.ReLU(inplace=True), nn.Dropout(dropout),
            nn.Linear(h2, num_classes),
        )

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        if x.ndim == 3:
            x = x.squeeze(1)
        return self.net(x)


def build_deep_model(model_name: str, num_classes: int = 3, width_mult: float = 1.0, dropout: float = 0.0) -> nn.Module:
    if model_name == "Env-MLP":
        return EnvMLP(num_classes=num_classes, width_mult=width_mult, dropout=dropout if dropout > 0 else 0.2)
    if model_name == "1D-CNN":
        return Standard1DCNN(num_classes=num_classes, width_mult=width_mult, dropout=dropout)
    elif model_name == "WDCNN":
        return WDCNN(num_classes=num_classes, width_mult=width_mult, dropout=dropout)
    elif model_name == "ResNet-1D":
        return ResNet1D(num_classes=num_classes, width_mult=width_mult, dropout=dropout)
    raise ValueError(f"Unknown deep model: {model_name}")


def train_and_predict_shallow(
    model_name: str,
    X_train: np.ndarray,
    y_train: np.ndarray,
    X_eval_dict: Dict[str, np.ndarray],
    seed: int = 42,
    hparams: Optional[Dict[str, Any]] = None,
) -> Tuple[Dict[str, np.ndarray], float]:
    """
    Trains Env-RF or Env-XGBoost and returns predicted probability matrices (N, 3) for each key in X_eval_dict.
    """
    set_all_seeds(seed)
    hp = hparams or {}
    t0 = time.perf_counter()
    if model_name == "Env-RF":
        clf = RandomForestClassifier(
            n_estimators=hp.get("n_estimators", 300),
            max_depth=hp.get("max_depth", None),
            max_features=hp.get("max_features", "sqrt"),
            class_weight="balanced",
            min_samples_leaf=hp.get("min_samples_leaf", 2),
            random_state=seed,
            n_jobs=-1,
        )
        clf.fit(X_train, y_train)
    elif model_name == "Env-XGBoost":
        # Compute balanced sample weights
        classes, counts = np.unique(y_train, return_counts=True)
        total = len(y_train)
        w_map = {c: total / (len(classes) * cnt) for c, cnt in zip(classes, counts)}
        sample_weights = np.array([w_map[y] for y in y_train], dtype=np.float32)
        clf = XGBClassifier(
            n_estimators=hp.get("n_estimators", 300),
            max_depth=hp.get("max_depth", 6),
            learning_rate=hp.get("learning_rate", 0.05),
            subsample=hp.get("subsample", 0.8),
            colsample_bytree=hp.get("colsample_bytree", 0.8),
            reg_lambda=hp.get("reg_lambda", 1.0),
            min_child_weight=hp.get("min_child_weight", 1),
            objective="multi:softprob",
            num_class=3,
            eval_metric="mlogloss",
            random_state=seed,
            n_jobs=4,
            tree_method="hist",
        )
        clf.fit(X_train, y_train, sample_weight=sample_weights)
    else:
        raise ValueError(f"Unknown shallow model: {model_name}")

    train_time = time.perf_counter() - t0
    probs_dict = {}
    for k, X_ev in X_eval_dict.items():
        probs_dict[k] = clf.predict_proba(X_ev).astype(np.float32)
    return probs_dict, train_time


def train_and_predict_deep(
    model_name: str,
    X_train: np.ndarray,
    y_train: np.ndarray,
    X_val: np.ndarray,
    y_val: np.ndarray,
    X_eval_dict: Dict[str, np.ndarray],
    seed: int = 42,
    max_epochs: int = 50,
    patience: int = 10,
    initial_batch_size: int = 128,
    ckpt_path: Optional[Path] = None,
    decisions_log_path: Optional[Path] = None,
    hparams: Optional[Dict[str, Any]] = None,
) -> Tuple[Dict[str, np.ndarray], float, int]:
    """
    Trains 1D-CNN, WDCNN, or ResNet-1D using PyTorch CUDA Automatic Mixed Precision (AMP),
    CosineAnnealingLR, early stopping on validation loss, automatic OOM batch-size halving,
    and epoch-level checkpoint resume.
    """
    set_all_seeds(seed)
    hp = hparams or {}
    lr = float(hp.get("learning_rate", 1e-3))
    weight_decay = float(hp.get("weight_decay", 1e-4))
    dropout = float(hp.get("dropout", 0.0))
    width_mult = float(hp.get("width_mult", 1.0))
    label_smoothing = float(hp.get("label_smoothing", 0.0))
    input_noise_std = float(hp.get("input_noise_std", 0.0))

    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    use_amp = device.type == "cuda"

    # Compute class weights to handle any slight class count differences
    classes, counts = np.unique(y_train, return_counts=True)
    weights = np.zeros(3, dtype=np.float32)
    for c, cnt in zip(classes, counts):
        weights[int(c)] = len(y_train) / (3.0 * cnt)
    class_weights_t = torch.tensor(weights, dtype=torch.float32, device=device)

    batch_size = int(hp.get("batch_size", initial_batch_size))
    while batch_size >= 16:
        try:
            set_all_seeds(seed)
            model = build_deep_model(model_name, num_classes=3, width_mult=width_mult, dropout=dropout).to(device)
            optimizer = torch.optim.AdamW(model.parameters(), lr=lr, weight_decay=weight_decay)
            scheduler = torch.optim.lr_scheduler.CosineAnnealingLR(optimizer, T_max=max_epochs, eta_min=1e-5)
            criterion = nn.CrossEntropyLoss(weight=class_weights_t, label_smoothing=label_smoothing)
            scaler = torch.amp.GradScaler("cuda", enabled=use_amp)

            start_epoch = 0
            best_val_loss = float("inf")
            best_state = {k: v.detach().cpu().clone() for k, v in model.state_dict().items()}
            epochs_no_improve = 0
            elapsed_prev = 0.0

            if ckpt_path is not None and ckpt_path.exists():
                try:
                    ckpt = torch.load(ckpt_path, map_location=device, weights_only=False)
                    if ckpt.get("batch_size") == batch_size:
                        model.load_state_dict(ckpt["model_state"])
                        optimizer.load_state_dict(ckpt["optimizer_state"])
                        scheduler.load_state_dict(ckpt["scheduler_state"])
                        start_epoch = ckpt["epoch"] + 1
                        best_val_loss = ckpt["best_val_loss"]
                        best_state = ckpt["best_state"]
                        epochs_no_improve = ckpt["epochs_no_improve"]
                        elapsed_prev = ckpt.get("elapsed_sec", 0.0)
                except Exception:
                    pass

            train_ds = TensorDataset(torch.from_numpy(X_train), torch.from_numpy(y_train).long())
            val_ds = TensorDataset(torch.from_numpy(X_val), torch.from_numpy(y_val).long())
            train_loader = DataLoader(train_ds, batch_size=batch_size, shuffle=True, drop_last=False)
            val_loader = DataLoader(val_ds, batch_size=batch_size * 2, shuffle=False)

            t0 = time.perf_counter()
            for epoch in range(start_epoch, max_epochs):
                model.train()
                for bx, by in train_loader:
                    bx = bx.to(device, non_blocking=True)
                    by = by.to(device, non_blocking=True)
                    if input_noise_std > 0.0:
                        bx = bx + torch.randn_like(bx) * input_noise_std
                    optimizer.zero_grad(set_to_none=True)
                    with torch.amp.autocast("cuda", enabled=use_amp):
                        logits = model(bx)
                        loss = criterion(logits, by)
                    scaler.scale(loss).backward()
                    scaler.step(optimizer)
                    scaler.update()
                scheduler.step()

                # Validation evaluation
                model.eval()
                val_loss_sum = 0.0
                val_n = 0
                with torch.no_grad():
                    for vx, vy in val_loader:
                        vx = vx.to(device, non_blocking=True)
                        vy = vy.to(device, non_blocking=True)
                        with torch.amp.autocast("cuda", enabled=use_amp):
                            vlogits = model(vx)
                            vloss = criterion(vlogits, vy)
                        val_loss_sum += float(vloss.item()) * len(vy)
                        val_n += len(vy)
                val_loss = val_loss_sum / max(1, val_n)

                if val_loss < best_val_loss - 1e-4:
                    best_val_loss = val_loss
                    best_state = {k: v.detach().cpu().clone() for k, v in model.state_dict().items()}
                    epochs_no_improve = 0
                else:
                    epochs_no_improve += 1

                if ckpt_path is not None:
                    ckpt_path.parent.mkdir(parents=True, exist_ok=True)
                    tmp_ckpt = ckpt_path.with_suffix(".tmp")
                    torch.save(
                        {
                            "epoch": epoch,
                            "batch_size": batch_size,
                            "model_state": model.state_dict(),
                            "optimizer_state": optimizer.state_dict(),
                            "scheduler_state": scheduler.state_dict(),
                            "best_val_loss": best_val_loss,
                            "best_state": best_state,
                            "epochs_no_improve": epochs_no_improve,
                            "elapsed_sec": elapsed_prev + (time.perf_counter() - t0),
                        },
                        tmp_ckpt,
                    )
                    _replace_with_retry(tmp_ckpt, ckpt_path)

                if epochs_no_improve >= patience:
                    break

            total_time = elapsed_prev + (time.perf_counter() - t0)
            model.load_state_dict({k: v.to(device) for k, v in best_state.items()})
            model.eval()

            probs_dict = {}
            with torch.no_grad():
                for k, X_ev in X_eval_dict.items():
                    ev_ds = TensorDataset(torch.from_numpy(X_ev))
                    ev_loader = DataLoader(ev_ds, batch_size=batch_size * 2, shuffle=False)
                    all_p = []
                    for (ex,) in ev_loader:
                        ex = ex.to(device, non_blocking=True)
                        with torch.amp.autocast("cuda", enabled=use_amp):
                            lg = model(ex)
                            pr = torch.softmax(lg.float(), dim=-1)
                        all_p.append(pr.cpu().numpy())
                    probs_dict[k] = np.concatenate(all_p, axis=0).astype(np.float32)

            if ckpt_path is not None and ckpt_path.exists():
                try:
                    ckpt_path.unlink()
                except Exception:
                    pass
            return probs_dict, total_time, batch_size

        except RuntimeError as e:
            if "out of memory" in str(e).lower() and batch_size > 16:
                if torch.cuda.is_available():
                    torch.cuda.empty_cache()
                new_bs = batch_size // 2
                if decisions_log_path is not None and decisions_log_path.exists():
                    with open(decisions_log_path, "a", encoding="utf-8") as df:
                        df.write(
                            f"| **D-OOM** | `{time.strftime('%Y-%m-%d %H:%M')}` | CUDA OOM on {model_name} | "
                            f"Batch size {batch_size} vs {new_bs} | Reduced batch size to {new_bs} after OOM. |\n"
                        )
                batch_size = new_bs
            else:
                raise
    raise RuntimeError(f"Failed to train {model_name} even at minimum batch size.")

