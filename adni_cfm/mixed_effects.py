"""Linear mixed-effects baseline for normalized transition deltas."""

from __future__ import annotations

import json
import warnings
from pathlib import Path

import numpy as np


class MixedEffectsBaseline:
    """Feature-wise mixed-effects model.

    The model predicts normalized deltas `X_t - X_prev`. For held-out patients it
    uses the population fixed-effect prediction and residual-bootstrap noise.
    """

    def __init__(self, n_dim_x: int, residual_scale: float = 1.0, ridge_alpha: float = 1e-3):
        self.n_dim_x = int(n_dim_x)
        self.residual_scale = float(residual_scale)
        self.ridge_alpha = float(ridge_alpha)
        self.models_ = []
        self.beta_fallback_ = []
        self.fixed_effects_ = None
        self.residuals_ = None
        self.used_statsmodels_ = False
        self.diagnostics_ = []

    def _design(self, y_np: np.ndarray) -> np.ndarray:
        return np.concatenate([np.ones((y_np.shape[0], 1), dtype=np.float32), y_np], axis=1)

    def fit(self, x_train, y_train, train_processed_df=None, **kwargs):
        x_np = np.asarray(x_train.detach().cpu().numpy() if hasattr(x_train, "detach") else x_train)
        y_np = np.asarray(y_train.detach().cpu().numpy() if hasattr(y_train, "detach") else y_train)
        design = self._design(y_np)
        target_delta = x_np - y_np[:, : self.n_dim_x]
        groups = None
        if train_processed_df is not None and "patient_id" in train_processed_df.columns:
            groups = train_processed_df["patient_id"].to_numpy()

        residual_cols = []
        self.diagnostics_ = []
        try:
            import statsmodels.api as sm
            if groups is None:
                raise RuntimeError("No patient groups supplied.")
            self.models_ = []
            for j in range(self.n_dim_x):
                model = sm.MixedLM(target_delta[:, j], design, groups=groups)
                fit = None
                warning_messages = []
                optimizer_attempts = []
                for method in ("lbfgs", "powell", "cg", "bfgs"):
                    try:
                        with warnings.catch_warnings(record=True) as caught:
                            warnings.simplefilter("always")
                            candidate = model.fit(
                                reml=False,
                                method=method,
                                maxiter=1000,
                                disp=False,
                            )
                    except Exception as method_exc:
                        optimizer_attempts.append(
                            {
                                "method": method,
                                "converged": False,
                                "warnings": [],
                                "error": str(method_exc),
                            }
                        )
                        continue
                    candidate_warnings = [str(w.message) for w in caught]
                    converged = bool(getattr(candidate, "converged", False))
                    optimizer_attempts.append(
                        {
                            "method": method,
                            "converged": converged,
                            "warnings": candidate_warnings,
                            "error": None,
                        }
                    )
                    if converged:
                        fit = candidate
                        warning_messages = candidate_warnings
                        break
                if fit is None:
                    raise RuntimeError(
                        f"MixedLM did not converge for feature {j}; optimizer attempts: "
                        + json.dumps(optimizer_attempts)
                    )
                self.models_.append(fit)
                residual_cols.append(np.asarray(fit.resid, dtype=np.float32))
                cov_re = np.asarray(fit.cov_re, dtype=np.float64)
                random_var = float(cov_re.ravel()[0]) if cov_re.size else np.nan
                self.diagnostics_.append(
                    {
                        "feature_idx": int(j),
                        "fit_type": "mixedlm",
                        "converged": True,
                        "selected_optimizer": optimizer_attempts[-1]["method"],
                        "optimizer_attempts": optimizer_attempts,
                        "random_intercept_variance": random_var,
                        "residual_variance": float(fit.scale),
                        "n_observations": int(design.shape[0]),
                        "n_groups": int(np.unique(groups).size),
                        "warnings": warning_messages,
                    }
                )
            self.used_statsmodels_ = True
            self.fixed_effects_ = np.stack(
                [np.asarray(fit.fe_params, dtype=np.float32) for fit in self.models_],
                axis=1,
            )
        except Exception as exc:  # pragma: no cover - depends on optional package/data
            warnings.warn(f"MixedLM failed or unavailable; falling back to ridge fixed effects. {exc}")
            self.models_ = []
            self.beta_fallback_ = []
            residual_cols = []
            xtx = design.T @ design
            penalty = self.ridge_alpha * np.eye(xtx.shape[0], dtype=np.float64)
            penalty[0, 0] = 0.0
            for j in range(self.n_dim_x):
                beta = np.linalg.solve(xtx + penalty, design.T @ target_delta[:, j])
                self.beta_fallback_.append(beta.astype(np.float32))
                residual_cols.append((target_delta[:, j] - design @ beta).astype(np.float32))
                self.diagnostics_.append(
                    {
                        "feature_idx": int(j),
                        "fit_type": "ridge_fixed_effects",
                        "converged": True,
                        "ridge_alpha": self.ridge_alpha,
                        "fallback_reason": str(exc),
                    }
                )
            self.used_statsmodels_ = False
            self.fixed_effects_ = np.stack(self.beta_fallback_, axis=1).astype(np.float32)

        self.residuals_ = np.stack(residual_cols, axis=1).astype(np.float32)
        return self

    def _predict_delta(self, y_cond_np: np.ndarray) -> np.ndarray:
        design = self._design(np.asarray(y_cond_np, dtype=np.float32))
        if self.fixed_effects_ is not None:
            return (design @ self.fixed_effects_).astype(np.float32)
        preds = []
        if self.used_statsmodels_:
            for fit in self.models_:
                preds.append(np.asarray(fit.predict(design), dtype=np.float32))
        else:
            for beta in self.beta_fallback_:
                preds.append((design @ beta).astype(np.float32))
        return np.stack(preds, axis=1)

    def sample(self, y_cond_np: np.ndarray, rng=None) -> np.ndarray:
        rng = np.random.default_rng() if rng is None else rng
        y_cond_np = np.asarray(y_cond_np, dtype=np.float32)
        mean = y_cond_np[:, : self.n_dim_x] + self._predict_delta(y_cond_np)
        if self.residuals_ is None or self.residual_scale == 0:
            return mean.astype(np.float32)
        idx = rng.integers(0, self.residuals_.shape[0], size=mean.shape[0])
        return (mean + self.residual_scale * self.residuals_[idx]).astype(np.float32)

    def save_diagnostics(self, path: str | Path) -> None:
        path = Path(path)
        path.parent.mkdir(parents=True, exist_ok=True)
        with open(path, "w", encoding="utf-8") as handle:
            json.dump(self.diagnostics_, handle, indent=2)

    def save_checkpoint(self, output_dir: str | Path) -> None:
        """Save the held-out-patient predictor in a pickle-free format."""

        if self.fixed_effects_ is None or self.residuals_ is None:
            raise RuntimeError("Mixed-effects model must be fitted before saving a checkpoint.")
        output_dir = Path(output_dir)
        output_dir.mkdir(parents=True, exist_ok=True)
        np.savez_compressed(
            output_dir / "model_checkpoint.npz",
            n_dim_x=np.asarray([self.n_dim_x], dtype=np.int64),
            residual_scale=np.asarray([self.residual_scale], dtype=np.float64),
            fixed_effects=np.asarray(self.fixed_effects_, dtype=np.float32),
            residuals=np.asarray(self.residuals_, dtype=np.float32),
        )

    def load_checkpoint(self, output_dir: str | Path) -> "MixedEffectsBaseline":
        """Load fixed effects and residuals without refitting statsmodels."""

        checkpoint_path = Path(output_dir) / "model_checkpoint.npz"
        if not checkpoint_path.exists():
            raise FileNotFoundError(
                "Mixed-effects test-only inference requires "
                f"{checkpoint_path}. Existing legacy runs must retain their saved test "
                "forecast or be trained once with the updated serializer."
            )
        with np.load(checkpoint_path, allow_pickle=False) as saved:
            saved_n_dim_x = int(np.asarray(saved["n_dim_x"]).reshape(-1)[0])
            saved_residual_scale = float(
                np.asarray(saved["residual_scale"]).reshape(-1)[0]
            )
            fixed_effects = np.asarray(saved["fixed_effects"], dtype=np.float32)
            residuals = np.asarray(saved["residuals"], dtype=np.float32)
        expected_shape = (1 + 2 * self.n_dim_x, self.n_dim_x)
        if saved_n_dim_x != self.n_dim_x or fixed_effects.shape != expected_shape:
            raise ValueError(
                "Mixed-effects checkpoint shape mismatch: "
                f"saved n_dim_x={saved_n_dim_x}, fixed_effects={fixed_effects.shape}, "
                f"expected n_dim_x={self.n_dim_x}, fixed_effects={expected_shape}."
            )
        if not np.isclose(saved_residual_scale, self.residual_scale):
            raise ValueError(
                "Mixed-effects residual-scale mismatch: "
                f"saved={saved_residual_scale}, requested={self.residual_scale}."
            )
        if residuals.ndim != 2 or residuals.shape[1] != self.n_dim_x:
            raise ValueError(
                f"Invalid mixed-effects residual checkpoint shape: {residuals.shape}."
            )
        self.fixed_effects_ = fixed_effects
        self.residuals_ = residuals
        self.models_ = []
        self.beta_fallback_ = []
        self.used_statsmodels_ = False
        self.loaded_checkpoint_paths_ = [checkpoint_path]
        return self
