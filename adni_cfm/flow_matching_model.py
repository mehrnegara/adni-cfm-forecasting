"""Trainable flow-matching model wrapper for the ADNI comparison workflow."""

from __future__ import annotations

import json
import hashlib
import warnings
from pathlib import Path

import numpy as np
import torch
from scipy import integrate

try:
    from .flow import Flow
except ImportError:  # pragma: no cover - direct script usage
    from flow import Flow


def _import_notebook_flow_class():
    return Flow


def _sha256(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as handle:
        while chunk := handle.read(1024 * 1024):
            digest.update(chunk)
    return digest.hexdigest()


def odeint_sampler_condition_batch(flow_model, x_start, y_cond, n_steps, ema=True):
    """ODE sampler with one conditioning row per generated sample path.

    Used for long-term rollouts, where later visits condition on each sample
    path's generated previous state.
    """

    flow_model.net.eval()
    if ema and hasattr(flow_model, "vel_ema"):
        flow_model.vel_ema.ema_model.eval()

    x_start = x_start.to(flow_model.device).float()
    y_cond = y_cond.to(flow_model.device).float()

    if y_cond.ndim == 1:
        y_cond = y_cond.view(1, -1).expand(x_start.shape[0], -1)
    elif y_cond.shape[0] == 1:
        y_cond = y_cond.expand(x_start.shape[0], -1)
    elif y_cond.shape[0] != x_start.shape[0]:
        raise ValueError(f"y_cond has {y_cond.shape[0]} rows but x_start has {x_start.shape[0]}.")

    t_eval = np.linspace(0.0, 1.0, int(n_steps))

    def ode_func(t, x_flat):
        sample = torch.tensor(
            x_flat,
            device=flow_model.device,
            dtype=torch.float32,
        ).reshape(x_start.shape)
        batch_time = torch.full((x_start.shape[0], 1), float(t), device=flow_model.device)
        with torch.no_grad():
            velocity = flow_model(sample, y_cond, batch_time, ema=ema)
        return velocity.detach().cpu().numpy().reshape(-1).astype(np.float64)

    res = integrate.solve_ivp(
        ode_func,
        (0.0, 1.0),
        x_start.reshape(-1).detach().cpu().numpy(),
        rtol=1e-5,
        atol=1e-5,
        method="RK45",
        dense_output=True,
    )
    if not res.success:
        warnings.warn(f"ODE solver did not report success: {res.message}")

    y = res.sol(t_eval)
    final_samples = torch.tensor(y[:, -1], dtype=torch.float32).reshape(x_start.shape)
    return final_samples.detach().cpu(), int(res.t.shape[0])


def fixed_step_sampler_condition_batch(flow_model, x_start, y_cond, n_steps, ema=True):
    """Deterministic midpoint ODE sampler used for checkpoint selection."""

    flow_model.net.eval()
    if ema and hasattr(flow_model, "vel_ema"):
        flow_model.vel_ema.ema_model.eval()
    x_t = x_start.to(flow_model.device).float()
    y_cond = y_cond.to(flow_model.device).float()
    if y_cond.shape[0] != x_t.shape[0]:
        raise ValueError("Checkpoint-selection conditions and paths must have equal rows.")
    times = torch.linspace(0.0, 1.0, int(n_steps), device=flow_model.device)
    with torch.no_grad():
        for step in range(1, len(times)):
            t_start = times[step - 1]
            t_end = times[step]
            dt = t_end - t_start
            t0 = torch.full((x_t.shape[0], 1), float(t_start), device=flow_model.device)
            tm = torch.full(
                (x_t.shape[0], 1), float(t_start + dt / 2.0), device=flow_model.device
            )
            midpoint = x_t + flow_model(x_t, y_cond, t0, ema=ema) * dt / 2.0
            x_t = x_t + flow_model(midpoint, y_cond, tm, ema=ema) * dt
    return x_t.detach().cpu()


class FlowMatchingModel:
    """Wrapper around ``adni_cfm.flow.Flow`` with the training defaults."""

    def __init__(
        self,
        n_dim_x: int,
        n_dim_y: int,
        width: int = 32,
        depth: int = 3,
        n_iters: int = 1500,
        batch_size: int = 1000,
        lr: float = 1e-3,
        activation: str = "ReLU",
        model_type: str = "modelNN2",
        prior_to_posterior: bool = False,
        ema: bool = True,
        n_ode_steps: int = 25,
        early_stopping: bool = True,
        early_stopping_patience: int = 5,
        early_stopping_min_delta_relative: float = 1e-3,
        early_stopping_min_updates: int = 10000,
        selection_eval_interval: int = 1000,
        selection_n_samples: int = 200,
        selection_seed: int = 142,
        selection_feature_indices: list[int] | None = None,
        device: str | None = None,
    ):
        self.n_dim_x = int(n_dim_x)
        self.n_dim_y = int(n_dim_y)
        self.width = int(width)
        self.depth = int(depth)
        self.n_iters = int(n_iters)
        self.batch_size = int(batch_size)
        self.lr = float(lr)
        self.activation = activation
        self.model_type = model_type
        self.prior_to_posterior = bool(prior_to_posterior)
        self.ema = bool(ema)
        self.n_ode_steps = int(n_ode_steps)
        self.early_stopping = bool(early_stopping)
        self.early_stopping_patience = int(early_stopping_patience)
        self.early_stopping_min_delta_relative = float(early_stopping_min_delta_relative)
        self.early_stopping_min_updates = int(early_stopping_min_updates)
        self.selection_eval_interval = int(selection_eval_interval)
        self.selection_n_samples = int(selection_n_samples)
        self.selection_seed = int(selection_seed)
        self.selection_feature_indices = list(
            range(self.n_dim_x) if selection_feature_indices is None else selection_feature_indices
        )
        if self.n_iters <= 0:
            raise ValueError("n_iters must be positive.")
        if self.batch_size <= 0:
            raise ValueError("batch_size must be positive.")
        if self.n_ode_steps < 2:
            raise ValueError("n_ode_steps must be at least 2.")
        if self.selection_eval_interval <= 0:
            raise ValueError("selection_eval_interval must be positive.")
        if self.selection_n_samples <= 0:
            raise ValueError("selection_n_samples must be positive.")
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
        self.flow_ = None
        self.loss_history_ = None
        self.validation_loss_history_ = None
        self.validation_loss_moving_avg_ = None
        self.selection_metric_updates_: list[int] = []
        self.selection_metric_values_: list[float] = []
        self.best_selection_metric_: float | None = None
        self.best_selection_iteration_: int | None = None
        self.stopped_iteration_: int | None = None
        self.stop_reason_: str | None = None

    def _initialize_flow(self):
        Flow = _import_notebook_flow_class()
        self.flow_ = Flow(
            n_dim_x=self.n_dim_x,
            n_dim_y=self.n_dim_y,
            width=self.width,
            depth=self.depth,
            activation=self.activation,
            model_type=self.model_type,
            device=self.device,
            prior_to_posterior=self.prior_to_posterior,
        )
        return self.flow_

    def fit(self, x_train, y_train, x_test=None, y_test=None, save_path=None, **kwargs):
        if x_test is None or y_test is None:
            raise ValueError("Flow matching training requires aligned validation data.")
        if self.prior_to_posterior:
            raise NotImplementedError("Notebook flow setup uses prior_to_posterior=False.")

        self._initialize_flow()

        if save_path is not None:
            Path(save_path, "checkpoints").mkdir(parents=True, exist_ok=True)

        losses = self.flow_.train(
            X=x_train,
            Y=y_train,
            X_test=x_test,
            Y_test=y_test,
            n_iters=self.n_iters,
            batch_size=self.batch_size,
            lr=self.lr,
            save_path=str(save_path) if save_path is not None else None,
            ema=self.ema,
            # Aligned validation is used only for the flow optimization
            # objective. Predictive metrics are computed later from a frozen
            # checkpoint on the sparse autoregressive validation rollout.
            validation_metric_fn=None,
            validation_metric_interval=self.selection_eval_interval,
            early_stopping=self.early_stopping,
            early_stopping_patience=self.early_stopping_patience,
            early_stopping_min_delta_relative=self.early_stopping_min_delta_relative,
            early_stopping_min_updates=self.early_stopping_min_updates,
        )
        (
            self.loss_history_,
            self.validation_loss_history_,
            self.validation_loss_moving_avg_,
        ) = losses
        self.selection_metric_updates_ = list(self.flow_.selection_metric_updates_)
        self.selection_metric_values_ = list(self.flow_.selection_metric_values_)
        self.best_selection_metric_ = self.flow_.best_selection_metric_
        self.best_selection_iteration_ = self.flow_.best_selection_iteration_
        self.stopped_iteration_ = self.flow_.stopped_iteration_
        self.stop_reason_ = self.flow_.stop_reason_

        if save_path is not None:
            save_path = Path(save_path)
            np.save(save_path / "train_loss.npy", np.asarray(self.loss_history_, dtype=np.float32))
            np.save(
                save_path / "validation_loss.npy",
                np.asarray(self.validation_loss_history_, dtype=np.float32),
            )
            np.save(
                save_path / "validation_loss_moving_avg.npy",
                np.asarray(self.validation_loss_moving_avg_, dtype=np.float32),
            )
            np.save(
                save_path / "selection_metric_updates.npy",
                np.asarray(self.selection_metric_updates_, dtype=np.int32),
            )
            legacy_crps_path = save_path / "selection_metric_normalized_crps.npy"
            if legacy_crps_path.exists():
                legacy_crps_path.replace(
                    save_path / "legacy_selection_metric_aligned_crps.npy"
                )
            np.save(
                save_path / "selection_metric_aligned_velocity_loss.npy",
                np.asarray(self.selection_metric_values_, dtype=np.float32),
            )
            torch.save(self.flow_.net.state_dict(), save_path / "model_final.pt")
            torch.save(
                self.flow_.vel_ema.ema_model.state_dict(), save_path / "ema_final.pt"
            )
            with open(save_path / "stopping_diagnostics.json", "w", encoding="utf-8") as handle:
                json.dump(
                    {
                        "maximum_updates": self.n_iters,
                        "stopped_update": self.stopped_iteration_,
                        "stop_reason": self.stop_reason_,
                        "best_update": self.best_selection_iteration_,
                        "best_aligned_validation_objective": self.best_selection_metric_,
                        "checkpoint_monitor": (
                            "aligned-validation EMA velocity-matching MSE moving average"
                        ),
                        "checkpoint_monitor_role": "optimization monitoring only",
                        "predictive_architecture_selection": (
                            "masked sparse-validation autoregressive rollout metrics"
                        ),
                        "selection_eval_interval": self.selection_eval_interval,
                        "early_stopping": self.early_stopping,
                        "early_stopping_patience_checks": self.early_stopping_patience,
                        "early_stopping_min_delta_relative": self.early_stopping_min_delta_relative,
                        "early_stopping_min_updates": self.early_stopping_min_updates,
                        "restored_best_checkpoint": self.best_selection_iteration_ is not None,
                    },
                    handle,
                    indent=2,
                )
            best_raw_path = save_path / "model_best.pt"
            best_ema_path = save_path / "ema_best.pt"
            if (
                self.best_selection_iteration_ is None
                or self.best_selection_metric_ is None
                or not best_raw_path.exists()
                or not best_ema_path.exists()
            ):
                raise RuntimeError(
                    "Flow training did not produce the aligned-objective-best raw/EMA "
                    "checkpoint pair required for frozen inference."
                )
            selection_manifest = {
                "schema_version": 2,
                "model": (
                    "flow_matching_delta"
                    if self.__class__.__name__ == "FlowMatchingDeltaModel"
                    else "flow_matching"
                ),
                "selection_split": "aligned_validation_pairs",
                "selection_metric": "EMA velocity-matching MSE moving average",
                "selection_role": "optimization_monitoring_only",
                "selected_update": int(self.best_selection_iteration_),
                "selected_metric_value": float(self.best_selection_metric_),
                "network_for_scoring": "ema",
                "predictive_architecture_selection": (
                    "masked sparse-validation autoregressive rollout metrics"
                ),
                "test_targets_read": False,
                "test_artifacts_opened": False,
                "raw_checkpoint": best_raw_path.name,
                "ema_checkpoint": best_ema_path.name,
                "raw_sha256": _sha256(best_raw_path),
                "ema_sha256": _sha256(best_ema_path),
            }
            temporary_manifest = save_path / "selected_checkpoint.json.tmp"
            with temporary_manifest.open("w", encoding="utf-8") as handle:
                json.dump(selection_manifest, handle, indent=2)
            temporary_manifest.replace(save_path / "selected_checkpoint.json")
        return self

    def load_checkpoint(self, output_dir: str | Path) -> "FlowMatchingModel":
        """Load objective-selected raw and EMA velocity networks for inference."""

        output_dir = Path(output_dir).resolve()
        selection_manifest_path = output_dir / "selected_checkpoint.json"
        self.loaded_checkpoint_selection_manifest_ = None
        if selection_manifest_path.exists():
            with selection_manifest_path.open("r", encoding="utf-8") as handle:
                selection = json.load(handle)
            required_manifest_keys = {
                "schema_version",
                "model",
                "selection_split",
                "selection_metric",
                "selection_role",
                "selected_update",
                "raw_checkpoint",
                "ema_checkpoint",
                "raw_sha256",
                "ema_sha256",
                "network_for_scoring",
                "test_targets_read",
                "test_artifacts_opened",
            }
            missing_keys = sorted(required_manifest_keys.difference(selection))
            if missing_keys:
                raise ValueError(
                    f"Checkpoint selection manifest is missing keys: {missing_keys}."
                )
            if int(selection["schema_version"]) < 2:
                raise ValueError(
                    "Refusing a legacy flow selection manifest whose checkpoint role "
                    "is not enforced. Reinstall selection from aligned velocity loss."
                )
            expected_model_name = (
                "flow_matching_delta"
                if self.__class__.__name__ == "FlowMatchingDeltaModel"
                else "flow_matching"
            )
            if selection["model"] != expected_model_name:
                raise ValueError(
                    "Flow checkpoint manifest model does not match the requested wrapper: "
                    f"saved={selection['model']!r}, requested={expected_model_name!r}."
                )
            if selection["selection_role"] != "optimization_monitoring_only":
                raise ValueError(
                    "Flow inference only accepts a checkpoint selected by the "
                    "aligned-validation optimization monitor."
                )
            if selection["selection_split"] != "aligned_validation_pairs":
                raise ValueError(
                    "Flow checkpoint selection must use aligned validation pairs only."
                )
            if selection["selection_metric"] != "EMA velocity-matching MSE moving average":
                raise ValueError(
                    "Flow checkpoint selection must use EMA velocity-matching loss; "
                    "the predictive composite proper score is reserved for sparse-validation "
                    "architecture selection."
                )
            if selection["network_for_scoring"] != "ema":
                raise ValueError("Flow inference requires an EMA-selected checkpoint.")
            if selection["test_targets_read"] is not False:
                raise ValueError(
                    "Refusing a flow checkpoint that was not selected independently of test targets."
                )
            if selection["test_artifacts_opened"] is not False:
                raise ValueError(
                    "Refusing a flow checkpoint selection that opened a held-out test artifact."
                )

            def resolve_selected_path(key):
                path = (output_dir / selection[key]).resolve()
                try:
                    path.relative_to(output_dir)
                except ValueError as exc:
                    raise ValueError(
                        f"Selected checkpoint escapes training_diagnostics: {path}."
                    ) from exc
                return path

            model_path = resolve_selected_path("raw_checkpoint")
            ema_path = resolve_selected_path("ema_checkpoint")
            expected_hashes = {
                model_path: selection["raw_sha256"],
                ema_path: selection["ema_sha256"],
            }
            for path, expected_hash in expected_hashes.items():
                if path.exists() and _sha256(path) != expected_hash:
                    raise ValueError(f"Selected checkpoint hash mismatch: {path}.")
            self.loaded_checkpoint_selection_manifest_ = selection_manifest_path
        else:
            model_path = output_dir / "model_best.pt"
            ema_path = output_dir / "ema_best.pt"
        required = [model_path, ema_path] if self.ema else [model_path]
        missing = [str(path) for path in required if not path.exists()]
        if missing:
            raise FileNotFoundError(
                "Flow checkpoint-only inference requires objective-selected checkpoint(s): "
                + ", ".join(missing)
            )
        self._initialize_flow()

        def load_state(path):
            try:
                return torch.load(path, map_location=self.device, weights_only=True)
            except TypeError:  # pragma: no cover - compatibility with older PyTorch
                return torch.load(path, map_location=self.device)

        self.flow_.net.load_state_dict(load_state(model_path), strict=True)
        if self.ema:
            self.flow_.vel_ema.ema_model.load_state_dict(load_state(ema_path), strict=True)
            self.flow_.vel_ema.ema_model.eval()
        self.flow_.net.eval()
        self.loaded_checkpoint_paths_ = required
        return self

    def sample(self, y_cond_np: np.ndarray, rng=None) -> np.ndarray:
        if self.flow_ is None:
            raise RuntimeError("FlowMatchingModel must be fitted before sampling.")
        if rng is None:
            x_start = torch.randn(int(y_cond_np.shape[0]), self.n_dim_x).float()
        else:
            seed = int(rng.integers(0, 2**31 - 1))
            generator = torch.Generator(device="cpu")
            generator.manual_seed(seed)
            x_start = torch.randn(
                int(y_cond_np.shape[0]),
                self.n_dim_x,
                generator=generator,
            ).float()
        y_cond = torch.from_numpy(np.asarray(y_cond_np, dtype=np.float32)).float()
        samples, _ = odeint_sampler_condition_batch(
            self.flow_,
            x_start,
            y_cond,
            n_steps=self.n_ode_steps,
            ema=self.ema,
        )
        return samples.numpy().astype(np.float32)


class FlowMatchingDeltaModel(FlowMatchingModel):
    """Flow matching on normalized transition deltas.

    The shared pipeline stores targets as normalized next states X_t. This
    variant trains the flow on X_t - X_prev, then adds sampled deltas back to
    the conditioning previous state so callers still receive X_t samples.
    """

    def fit(self, x_train, y_train, x_test=None, y_test=None, save_path=None, **kwargs):
        if x_test is None or y_test is None:
            raise ValueError("Delta flow matching requires x_test and y_test.")

        x_train_delta = x_train - y_train[:, : self.n_dim_x]
        x_test_delta = x_test - y_test[:, : self.n_dim_x]
        return super().fit(
            x_train_delta,
            y_train,
            x_test=x_test_delta,
            y_test=y_test,
            save_path=save_path,
            **kwargs,
        )

    def sample(self, y_cond_np: np.ndarray, rng=None) -> np.ndarray:
        delta_samples = super().sample(y_cond_np, rng=rng)
        prev = np.asarray(y_cond_np[:, : self.n_dim_x], dtype=np.float32)
        return (prev + delta_samples).astype(np.float32)
