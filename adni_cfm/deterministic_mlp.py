"""Deterministic nonlinear transition baseline."""

from __future__ import annotations

import json
from pathlib import Path

import numpy as np
import torch
import torch.nn as nn

try:
    from .validation_selection import relative_improvement
except ImportError:  # pragma: no cover - direct script usage
    from validation_selection import relative_improvement


class DeterministicMLPNet(nn.Module):
    """Map ``[previous state, context]`` to a normalized transition delta."""

    def __init__(self, n_dim_y: int, n_dim_x: int, width: int = 64, depth: int = 3):
        super().__init__()
        if int(depth) < 1:
            raise ValueError("depth must be at least 1.")
        layers: list[nn.Module] = [nn.Linear(n_dim_y, width), nn.ReLU()]
        for _ in range(int(depth) - 1):
            layers.extend([nn.Linear(width, width), nn.ReLU()])
        layers.append(nn.Linear(width, n_dim_x))
        self.net = nn.Sequential(*layers)

    def forward(self, y):
        return self.net(y)


class DeterministicMLP:
    """MSE-trained point transition model with the common rollout interface.

    The network predicts ``X_t - X_prev`` in normalized space and ``sample``
    adds that delta back to the previous state. This keeps the target
    parameterization identical to the linear mixed-effects and primary flow
    models while still returning a next-state prediction to the rollout code.

    Diagnosis follows the same ordinal numeric representation used by the
    mixed-effects, heteroscedastic Gaussian, and flow models. During
    rollout, the shared projection code maps it to exactly class 0, 1, or 2
    before autoregressive feedback.
    """

    def __init__(
        self,
        n_dim_x: int,
        n_dim_y: int,
        width: int = 64,
        depth: int = 3,
        n_epochs: int = 1000,
        batch_size: int = 128,
        lr: float = 1e-3,
        early_stopping: bool = True,
        early_stopping_patience: int = 200,
        early_stopping_min_delta_relative: float = 1e-3,
        early_stopping_min_updates: int = 500,
        selection_feature_indices: list[int] | None = None,
        device: str | None = None,
        verbose: bool = False,
    ):
        self.n_dim_x = int(n_dim_x)
        self.n_dim_y = int(n_dim_y)
        self.width = int(width)
        self.depth = int(depth)
        self.n_epochs = int(n_epochs)
        self.batch_size = int(batch_size)
        self.lr = float(lr)
        self.early_stopping = bool(early_stopping)
        self.early_stopping_patience = int(early_stopping_patience)
        self.early_stopping_min_delta_relative = float(early_stopping_min_delta_relative)
        self.early_stopping_min_updates = int(early_stopping_min_updates)
        self.selection_feature_indices = list(
            range(self.n_dim_x) if selection_feature_indices is None else selection_feature_indices
        )
        if self.n_epochs <= 0:
            raise ValueError("n_epochs must be positive.")
        if self.batch_size <= 0:
            raise ValueError("batch_size must be positive.")
        if self.early_stopping_patience <= 0:
            raise ValueError("early_stopping_patience must be positive.")
        if self.early_stopping_min_updates < 0:
            raise ValueError("early_stopping_min_updates cannot be negative.")
        if self.early_stopping_min_delta_relative < 0.0:
            raise ValueError("early_stopping_min_delta_relative cannot be negative.")
        if not self.selection_feature_indices or any(
            index < 0 or index >= self.n_dim_x for index in self.selection_feature_indices
        ):
            raise ValueError("selection_feature_indices must be valid and non-empty.")
        self.device = torch.device(device or ("cuda" if torch.cuda.is_available() else "cpu"))
        self.verbose = bool(verbose)
        self.net = DeterministicMLPNet(
            self.n_dim_y,
            self.n_dim_x,
            width=self.width,
            depth=self.depth,
        ).to(self.device)
        self.train_loss_history_: list[float] = []
        self.validation_loss_history_: list[float] = []
        self.selection_metric_history_: list[float] = []
        self.best_update_: int | None = None
        self.best_selection_metric_: float | None = None
        self.stopped_update_: int | None = None
        self.stop_reason_: str | None = None

    def _tensor(self, value):
        return torch.as_tensor(value, dtype=torch.float32, device=self.device)

    def fit(self, x_train, y_train, x_test=None, y_test=None, save_path=None, **kwargs):
        x = self._tensor(x_train)
        y = self._tensor(y_train)
        x_validation = None if x_test is None else self._tensor(x_test)
        y_validation = None if y_test is None else self._tensor(y_test)
        if (x_validation is None) != (y_validation is None):
            raise ValueError("x_test and y_test must either both be supplied or both be omitted.")
        if self.early_stopping and x_validation is None:
            raise ValueError("Early stopping requires aligned validation data.")

        optimizer = torch.optim.Adam(self.net.parameters(), lr=self.lr)
        n_rows = int(x.shape[0])
        if n_rows == 0:
            raise ValueError("Cannot fit deterministic MLP with zero training rows.")

        self.train_loss_history_ = []
        self.validation_loss_history_ = []
        self.selection_metric_history_ = []
        self.best_update_ = None
        self.best_selection_metric_ = None
        self.stopped_update_ = None
        self.stop_reason_ = None
        best_metric = np.inf
        best_state = None
        stale_updates = 0
        for epoch in range(self.n_epochs):
            self.net.train()
            idx = torch.randint(
                0,
                n_rows,
                (min(self.batch_size, n_rows),),
                device=self.device,
            )
            target_delta = x[idx] - y[idx, : self.n_dim_x]
            prediction_delta = self.net(y[idx])
            loss = torch.mean((target_delta - prediction_delta) ** 2)
            optimizer.zero_grad()
            loss.backward()
            optimizer.step()
            self.train_loss_history_.append(float(loss.detach().cpu()))

            if x_validation is not None:
                self.net.eval()
                with torch.no_grad():
                    validation_target_delta = (
                        x_validation - y_validation[:, : self.n_dim_x]
                    )
                    validation_prediction_delta = self.net(y_validation)
                    validation_loss = torch.mean(
                        (validation_target_delta - validation_prediction_delta) ** 2
                    )
                self.validation_loss_history_.append(float(validation_loss.detach().cpu()))
                selection_value = float(validation_loss.detach().cpu())
                self.selection_metric_history_.append(selection_value)
                if relative_improvement(
                    selection_value,
                    best_metric,
                    self.early_stopping_min_delta_relative,
                ):
                    best_metric = selection_value
                    self.best_update_ = epoch + 1
                    best_state = {
                        key: value.detach().cpu().clone()
                        for key, value in self.net.state_dict().items()
                    }
                    stale_updates = 0
                elif epoch + 1 >= self.early_stopping_min_updates:
                    stale_updates += 1

            if self.verbose and (epoch + 1) % 250 == 0:
                message = (
                    f"deterministic_mlp epoch {epoch + 1}/{self.n_epochs}: "
                    f"train_mse={self.train_loss_history_[-1]:.5f}"
                )
                if self.validation_loss_history_:
                    message += f", validation_mse={self.validation_loss_history_[-1]:.5f}"
                print(message)

            if (
                self.early_stopping
                and x_validation is not None
                and epoch + 1 >= self.early_stopping_min_updates
                and stale_updates >= self.early_stopping_patience
            ):
                self.stopped_update_ = epoch + 1
                self.stop_reason_ = "early_stopping"
                if self.verbose:
                    print(
                        "deterministic_mlp early stopping at update "
                        f"{self.stopped_update_}; best aligned delta MSE "
                        f"{best_metric:.6f} at update {self.best_update_}."
                    )
                break

        if best_state is not None:
            self.net.load_state_dict(best_state)
            self.best_selection_metric_ = float(best_metric)
        if self.stopped_update_ is None:
            self.stopped_update_ = len(self.train_loss_history_)
            self.stop_reason_ = "maximum_updates"

        if save_path is not None:
            self.save(Path(save_path))
        return self

    def sample(self, y_cond_np: np.ndarray, rng=None) -> np.ndarray:
        del rng  # The deterministic baseline intentionally has no sampling noise.
        y = self._tensor(np.asarray(y_cond_np, dtype=np.float32))
        self.net.eval()
        with torch.no_grad():
            prediction_delta = self.net(y)
            prediction = y[:, : self.n_dim_x] + prediction_delta
        return prediction.detach().cpu().numpy().astype(np.float32)

    def load_checkpoint(self, output_dir: str | Path) -> "DeterministicMLP":
        """Load the aligned-objective-selected network without invoking ``fit``."""

        output_dir = Path(output_dir)
        config_path = output_dir / "model_config.json"
        checkpoint_path = output_dir / "model_best.pt"
        missing = [str(path) for path in (config_path, checkpoint_path) if not path.exists()]
        if missing:
            raise FileNotFoundError(
                "Deterministic MLP checkpoint-only inference requires: " + ", ".join(missing)
            )
        with config_path.open("r", encoding="utf-8") as handle:
            saved = json.load(handle)
        expected = {
            "model": "deterministic_mlp",
            "n_dim_x": self.n_dim_x,
            "n_dim_y": self.n_dim_y,
            "width": self.width,
            "depth": self.depth,
        }
        mismatches = {
            key: {"saved": saved.get(key), "requested": value}
            for key, value in expected.items()
            if saved.get(key) != value
        }
        if mismatches:
            raise ValueError(
                f"Deterministic MLP checkpoint configuration mismatch: {mismatches}"
            )
        try:
            state = torch.load(checkpoint_path, map_location=self.device, weights_only=True)
        except TypeError:  # pragma: no cover - compatibility with older PyTorch
            state = torch.load(checkpoint_path, map_location=self.device)
        self.net.load_state_dict(state, strict=True)
        self.net.eval()
        self.loaded_checkpoint_paths_ = [checkpoint_path]
        return self

    def save(self, output_dir: str | Path) -> None:
        output_dir = Path(output_dir)
        output_dir.mkdir(parents=True, exist_ok=True)
        torch.save(self.net.state_dict(), output_dir / "model_final.pt")
        torch.save(self.net.state_dict(), output_dir / "model_best.pt")
        np.save(
            output_dir / "train_loss.npy",
            np.asarray(self.train_loss_history_, dtype=np.float32),
        )
        if self.validation_loss_history_:
            np.save(
                output_dir / "validation_loss.npy",
                np.asarray(self.validation_loss_history_, dtype=np.float32),
            )
            legacy_crps_path = output_dir / "selection_metric_normalized_crps.npy"
            if legacy_crps_path.exists():
                legacy_crps_path.replace(
                    output_dir / "legacy_selection_metric_aligned_crps.npy"
                )
            np.save(
                output_dir / "selection_metric_aligned_delta_mse.npy",
                np.asarray(self.selection_metric_history_, dtype=np.float32),
            )
        with open(output_dir / "model_config.json", "w", encoding="utf-8") as handle:
            json.dump(
                {
                    "model": "deterministic_mlp",
                    "n_dim_x": self.n_dim_x,
                    "n_dim_y": self.n_dim_y,
                    "width": self.width,
                    "depth": self.depth,
                    "n_epochs": self.n_epochs,
                    "batch_size": self.batch_size,
                    "lr": self.lr,
                    "early_stopping": self.early_stopping,
                    "early_stopping_patience": self.early_stopping_patience,
                    "early_stopping_min_delta_relative": self.early_stopping_min_delta_relative,
                    "early_stopping_min_updates": self.early_stopping_min_updates,
                    "checkpoint_monitor": "aligned-validation normalized delta MSE",
                    "checkpoint_monitor_role": "optimization monitoring only",
                    "predictive_architecture_selection": (
                        "masked sparse-validation autoregressive rollout metrics"
                    ),
                    "selection_feature_indices": self.selection_feature_indices,
                    "best_update": self.best_update_,
                    "best_aligned_validation_objective": self.best_selection_metric_,
                    "stopped_update": self.stopped_update_,
                    "stop_reason": self.stop_reason_,
                    "target_space": "normalized transition delta",
                    "loss": "mean squared error over normalized transition deltas",
                },
                handle,
                indent=2,
            )
