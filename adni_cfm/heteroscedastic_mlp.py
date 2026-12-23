"""Heteroscedastic Gaussian MLP baseline."""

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


class GaussianMLPNet(nn.Module):
    def __init__(self, n_dim_y: int, n_dim_x: int, width: int = 64, depth: int = 3):
        super().__init__()
        layers = [nn.Linear(n_dim_y, width), nn.ReLU()]
        for _ in range(depth - 1):
            layers.extend([nn.Linear(width, width), nn.ReLU()])
        layers.append(nn.Linear(width, 2 * n_dim_x))
        self.net = nn.Sequential(*layers)
        self.n_dim_x = n_dim_x

    def forward(self, y):
        out = self.net(y)
        mean, logvar = out[:, : self.n_dim_x], out[:, self.n_dim_x :]
        return mean, torch.clamp(logvar, min=-8.0, max=6.0)


class HeteroscedasticGaussianMLP:
    """Diagonal Gaussian model of normalized transition deltas.

    Samples are translated by the previous state before being returned, so
    the public interface always produces a normalized next state.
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
        early_stopping_patience: int = 300,
        early_stopping_min_delta_relative: float = 1e-3,
        early_stopping_min_updates: int = 1000,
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
        self.net = GaussianMLPNet(n_dim_y, n_dim_x, width=width, depth=depth).to(self.device)
        self.train_loss_history_: list[float] = []
        self.validation_loss_history_: list[float] = []
        self.selection_metric_history_: list[float] = []
        self.best_update_: int | None = None
        self.best_selection_metric_: float | None = None
        self.stopped_update_: int | None = None
        self.stop_reason_: str | None = None

    def _tensor(self, value):
        return torch.as_tensor(value, dtype=torch.float32).to(self.device)

    @staticmethod
    def _nll(x, mean, logvar):
        return 0.5 * (((x - mean) ** 2) * torch.exp(-logvar) + logvar).mean()

    def fit(self, x_train, y_train, x_test=None, y_test=None, save_path=None, **kwargs):
        x = self._tensor(x_train)
        y = self._tensor(y_train)
        x_validation = None if x_test is None else self._tensor(x_test)
        y_validation = None if y_test is None else self._tensor(y_test)
        if (x_validation is None) != (y_validation is None):
            raise ValueError("x_test and y_test must either both be supplied or both be omitted.")
        if self.early_stopping and x_validation is None:
            raise ValueError("Early stopping requires aligned validation data.")
        opt = torch.optim.Adam(self.net.parameters(), lr=self.lr)
        n = x.shape[0]
        if n == 0:
            raise ValueError("Cannot fit heteroscedastic MLP with zero training rows.")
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
            idx = torch.randint(0, n, (min(self.batch_size, n),), device=self.device)
            mean_delta, logvar = self.net(y[idx])
            target_delta = x[idx] - y[idx, : self.n_dim_x]
            loss = self._nll(target_delta, mean_delta, logvar)
            opt.zero_grad()
            loss.backward()
            opt.step()
            self.train_loss_history_.append(float(loss.detach().cpu()))
            if x_validation is not None:
                self.net.eval()
                with torch.no_grad():
                    val_mean_delta, val_logvar = self.net(y_validation)
                    validation_target_delta = (
                        x_validation - y_validation[:, : self.n_dim_x]
                    )
                    validation_loss = self._nll(
                        validation_target_delta, val_mean_delta, val_logvar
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
                    f"hetero_mlp epoch {epoch + 1}/{self.n_epochs}: "
                    f"train_nll={self.train_loss_history_[-1]:.5f}"
                )
                if self.validation_loss_history_:
                    message += f", validation_nll={self.validation_loss_history_[-1]:.5f}"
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
                        "hetero_mlp early stopping at update "
                        f"{self.stopped_update_}; best aligned Gaussian NLL "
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
            self.save(save_path)
        return self

    def sample(self, y_cond_np: np.ndarray, rng=None) -> np.ndarray:
        y = self._tensor(y_cond_np)
        self.net.eval()
        with torch.no_grad():
            mean_delta, logvar = self.net(y)
            if rng is None:
                eps = torch.randn_like(mean_delta)
            else:
                eps_np = rng.standard_normal(tuple(mean_delta.shape)).astype(np.float32)
                eps = torch.from_numpy(eps_np).to(self.device)
            samples = (
                y[:, : self.n_dim_x]
                + mean_delta
                + eps * torch.exp(0.5 * logvar)
            )
        return samples.detach().cpu().numpy().astype(np.float32)

    def load_checkpoint(self, output_dir: str | Path) -> "HeteroscedasticGaussianMLP":
        """Load the aligned-objective-selected network without invoking ``fit``."""

        output_dir = Path(output_dir)
        config_path = output_dir / "model_config.json"
        checkpoint_path = output_dir / "model_best.pt"
        missing = [str(path) for path in (config_path, checkpoint_path) if not path.exists()]
        if missing:
            raise FileNotFoundError(
                "Gaussian MLP checkpoint-only inference requires: " + ", ".join(missing)
            )
        with config_path.open("r", encoding="utf-8") as handle:
            saved = json.load(handle)
        expected = {
            "model": "hetero_mlp",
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
                f"Gaussian MLP checkpoint configuration mismatch: {mismatches}"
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
                output_dir / "selection_metric_aligned_gaussian_nll.npy",
                np.asarray(self.selection_metric_history_, dtype=np.float32),
            )
        with open(output_dir / "model_config.json", "w", encoding="utf-8") as handle:
            json.dump(
                {
                    "model": "hetero_mlp",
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
                    "checkpoint_monitor": "aligned-validation normalized Gaussian NLL",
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
                    "loss": "diagonal Gaussian negative log likelihood over normalized transition deltas",
                },
                handle,
                indent=2,
            )
