"""Quantile additive demand model with local scoring and gradient sampling.

The model represents each univariate effect by a centered basis on log1p-demand
(to capture multiplicative seasonality and weekday surges without exponential
extrapolation blow-ups), then fits blockwise via warm-started backfitting. Each
block's nonsmooth pinball objective is minimized with a vectorized
gradient-sampling descent direction, a local-scoring smoother, and Armijo line
search, followed by optional out-of-sample log-space quantile calibration.
"""

from __future__ import annotations

from dataclasses import dataclass
from typing import Dict, Iterable, Optional

import numpy as np
from sklearn.preprocessing import SplineTransformer


QUANTILES = (0.1, 0.5, 0.9)


def pinball_loss(y: np.ndarray, q: np.ndarray, alpha: float) -> float:
    """Mean quantile (pinball) loss."""
    residual = np.asarray(y, dtype=float) - np.asarray(q, dtype=float)
    return float(np.mean(np.maximum(alpha * residual, (alpha - 1.0) * residual)))


def pinball_subgradient(y: np.ndarray, q: np.ndarray, alpha: float) -> np.ndarray:
    """Elementwise subgradient of pinball loss with respect to q."""
    residual = np.asarray(y, dtype=float) - np.asarray(q, dtype=float)
    grad = np.where(residual > 0, -alpha, 1.0 - alpha)
    grad[residual == 0] = 0.5 - alpha
    return grad / max(len(residual), 1)


def _difference_penalty(size: int, cyclic: bool = False) -> np.ndarray:
    """Second-difference roughness matrix for a coefficient vector."""
    if size < 3:
        return np.eye(size, dtype=float) * 1e-3
    if cyclic:
        d2 = np.zeros((size, size), dtype=float)
        for i in range(size):
            d2[i, i] = -2.0
            d2[i, (i - 1) % size] = 1.0
            d2[i, (i + 1) % size] = 1.0
    else:
        d2 = np.diff(np.eye(size), n=2, axis=0)
    return d2.T @ d2


def _smooth_update(direction: np.ndarray, penalty: np.ndarray, strength: float) -> np.ndarray:
    """Local scoring smoother applied to a coefficient update."""
    if strength <= 0 or not len(direction):
        return direction
    return np.linalg.solve(np.eye(len(direction)) + strength * penalty, direction)


def _minimum_norm_hull(gradients: np.ndarray, iterations: int = 30) -> np.ndarray:
    """Find the minimum-norm point in the sampled-gradient convex hull via simplex PGD."""
    count = gradients.shape[0]
    weights = np.full(count, 1.0 / count, dtype=float)
    gram = gradients @ gradients.T
    lipschitz = float(np.linalg.norm(gram, ord=2)) + 1e-9
    step = 1.0 / lipschitz
    for _ in range(iterations):
        weights = np.maximum(weights - step * (gram @ weights), 0.0)
        total = float(weights.sum())
        weights = weights / total if total > 0 else np.full(count, 1.0 / count, dtype=float)
    return weights @ gradients


def _gradient_sample_direction(
    theta: np.ndarray,
    y: np.ndarray,
    base: np.ndarray,
    design: np.ndarray,
    alpha: float,
    penalty: np.ndarray,
    penalty_weight: float,
    epsilon: float,
    rng: np.random.Generator,
) -> np.ndarray:
    """Sample block subgradients around theta in one vectorized pass and combine them."""
    dim = len(theta)
    directions = rng.normal(size=(dim + 1, dim))
    directions /= np.maximum(np.linalg.norm(directions, axis=1, keepdims=True), 1e-12)
    points = np.vstack([theta, theta[None, :] + epsilon * directions])

    predictions = base[:, None] + design @ points.T
    residuals = y[:, None] - predictions
    subgrads = np.where(residuals > 0, -alpha, 1.0 - alpha)
    subgrads[residuals == 0] = 0.5 - alpha
    subgrads /= max(len(y), 1)

    gradients = (design.T @ subgrads).T + penalty_weight * (points @ penalty.T)
    return _minimum_norm_hull(gradients)


def _fit_block(
    y: np.ndarray,
    base: np.ndarray,
    design: np.ndarray,
    alpha: float,
    penalty: np.ndarray,
    penalty_weight: float,
    smoother_strength: float,
    rng: np.random.Generator,
    max_iter: int,
    initial_theta: Optional[np.ndarray] = None,
) -> np.ndarray:
    """Fit or warm-start one additive component using GSA directions and Armijo search."""
    theta = (
        np.zeros(design.shape[1], dtype=float)
        if initial_theta is None
        else np.asarray(initial_theta, dtype=float).copy()
    )
    if design.shape[1] == 0:
        return theta

    epsilon = max(float(np.std(y)) * 0.08, 0.03)
    tolerance = 1e-3

    def objective(candidate: np.ndarray) -> float:
        return pinball_loss(y, base + design @ candidate, alpha) + 0.5 * penalty_weight * float(
            candidate @ penalty @ candidate
        )

    value = objective(theta)
    for _ in range(max_iter):
        gradient = _gradient_sample_direction(
            theta, y, base, design, alpha, penalty, penalty_weight, epsilon, rng
        )
        norm = float(np.linalg.norm(gradient))
        if norm <= tolerance:
            epsilon *= 0.5
            tolerance *= 0.5
            if epsilon < 1e-4:
                break
            continue

        direction = -_smooth_update(gradient, penalty, smoother_strength)
        directional = float(np.dot(gradient, direction))
        if directional >= 0:
            direction = -gradient
            directional = -norm * norm

        step = 1.0
        accepted = False
        while step >= 1e-5:
            trial = theta + step * direction
            trial_value = objective(trial)
            if trial_value <= value + 1e-4 * step * directional:
                theta, value, accepted = trial, trial_value, True
                break
            step *= 0.5
        if not accepted:
            epsilon *= 0.5
            if epsilon < 1e-4:
                break
    return theta


@dataclass
class _AdditiveBlock:
    name: str
    kind: str
    transformer: object
    center: np.ndarray
    penalty: np.ndarray
    smoother_strength: float


class _LinearFallbackBasis:
    """Fallback transformer when a lag column has too few distinct values for splines."""

    def fit_transform(self, values: np.ndarray) -> np.ndarray:
        return np.asarray(values, dtype=float)

    def transform(self, values: np.ndarray) -> np.ndarray:
        return np.asarray(values, dtype=float)


class QuantileAdditiveModel:
    """Centered log-scale additive demand quantiles for calendar and lag features."""

    def __init__(
        self,
        quantiles: Iterable[float] = QUANTILES,
        smoothness: float = 0.005,
        backfit_sweeps: int = 5,
        gsa_iterations: int = 20,
        use_log_target: bool = True,
        random_state: int = 42,
    ) -> None:
        self.quantiles = tuple(float(q) for q in quantiles)
        self.smoothness = float(smoothness)
        self.backfit_sweeps = int(backfit_sweeps)
        self.gsa_iterations = int(gsa_iterations)
        self.use_log_target = bool(use_log_target)
        self.random_state = int(random_state)
        self.blocks: list[_AdditiveBlock] = []
        self.coefficients: Dict[float, list[np.ndarray]] = {}
        self.intercepts: Dict[float, float] = {}
        self.calibrations: Dict[float, float] = {q: 0.0 for q in self.quantiles}
        self._log_cap: float = 12.0

    @staticmethod
    def _values(frame) -> Dict[str, np.ndarray]:
        return {
            "weekday": np.asarray(frame["day_of_week"], dtype=float),
            "season": np.asarray(frame["day_of_year"], dtype=float),
            "month": np.asarray(frame["month"], dtype=float),
            "lag_1": np.log1p(np.maximum(np.asarray(frame["lag_1"], dtype=float), 0.0)),
            "lag_7": np.log1p(np.maximum(np.asarray(frame["lag_7"], dtype=float), 0.0)),
            "rolling_7": np.log1p(np.maximum(np.asarray(frame["rolling_7"], dtype=float), 0.0)),
        }

    @staticmethod
    def _annual_harmonics(day_of_year: np.ndarray) -> np.ndarray:
        return np.column_stack([
            fn(2.0 * np.pi * harmonic * day_of_year / 365.25)
            for harmonic in (1, 2, 3, 4)
            for fn in (np.sin, np.cos)
        ])

    def _fit_design(self, frame) -> list[np.ndarray]:
        values = self._values(frame)
        self.blocks = []
        designs = []

        weekday = np.eye(7)[values["weekday"].astype(int) % 7]
        weekday_center = weekday.mean(axis=0)
        self.blocks.append(
            _AdditiveBlock("weekday", "weekday", None, weekday_center, _difference_penalty(7, cyclic=True), 0.5)
        )
        designs.append(weekday - weekday_center)

        annual = self._annual_harmonics(values["season"])
        annual_center = annual.mean(axis=0)
        self.blocks.append(
            _AdditiveBlock("season", "season", None, annual_center, np.eye(annual.shape[1]) * 0.01, 0.10)
        )
        designs.append(annual - annual_center)

        # Include month indicators only when enough distinct months are present to avoid dead zero columns.
        months = values["month"].astype(int)
        if len(np.unique(months)) >= 6:
            month_mat = np.eye(12)[np.clip(months - 1, 0, 11)]
            month_center = month_mat.mean(axis=0)
            self.blocks.append(
                _AdditiveBlock("month", "month", None, month_center, _difference_penalty(12, cyclic=True), 0.40)
            )
            designs.append(month_mat - month_center)

        for name in ("lag_1", "lag_7", "rolling_7"):
            raw = values[name].reshape(-1, 1)
            unique_count = len(np.unique(np.round(raw, 6)))
            if unique_count >= 6:
                n_knots = min(5, max(3, unique_count // 2))
                transformer = SplineTransformer(n_knots=n_knots, degree=2, knots="quantile", include_bias=False)
                basis = transformer.fit_transform(raw)
            else:
                transformer = _LinearFallbackBasis()
                basis = transformer.fit_transform(raw)
            center = basis.mean(axis=0)
            penalty = _difference_penalty(basis.shape[1])
            self.blocks.append(_AdditiveBlock(name, "spline", transformer, center, penalty, 0.35))
            designs.append(basis - center)

        return designs

    def _transform_design(self, frame) -> list[np.ndarray]:
        values = self._values(frame)
        matrices = []
        for block in self.blocks:
            if block.kind == "weekday":
                raw = np.eye(7)[values["weekday"].astype(int) % 7]
            elif block.kind == "season":
                raw = self._annual_harmonics(values["season"])
            elif block.kind == "month":
                months = values["month"].astype(int)
                raw = np.eye(12)[np.clip(months - 1, 0, 11)]
            else:
                raw = block.transformer.transform(values[block.name].reshape(-1, 1))
            matrices.append(raw - block.center)
        return matrices

    def _raw_linear_predictions(self, frame) -> np.ndarray:
        designs = self._transform_design(frame)
        columns = []
        for alpha in self.quantiles:
            pred = np.full(len(frame), self.intercepts[alpha], dtype=float)
            for design, coef in zip(designs, self.coefficients[alpha]):
                pred += design @ coef
            columns.append(pred)
        return np.column_stack(columns)

    def fit(self, frame, target: np.ndarray) -> "QuantileAdditiveModel":
        """Fit quantile-specific additive effects by warm-started local scoring and GSA."""
        y_raw = np.maximum(np.asarray(target, dtype=float), 0.0)
        y = np.log1p(y_raw) if self.use_log_target else y_raw
        if self.use_log_target and len(y):
            self._log_cap = max(float(np.max(y)) * 1.25, float(np.quantile(y, 0.99)) + 1.25, 1.0)

        designs = self._fit_design(frame)
        rng = np.random.default_rng(self.random_state)
        self.coefficients = {}
        self.intercepts = {}
        self.calibrations = {q: 0.0 for q in self.quantiles}

        for alpha in self.quantiles:
            intercept = float(np.quantile(y, alpha))
            coefs = [np.zeros(matrix.shape[1], dtype=float) for matrix in designs]
            prediction = np.full(len(y), intercept, dtype=float)

            for _ in range(self.backfit_sweeps):
                intercept += float(np.quantile(y - prediction, alpha))
                prediction = np.full(len(y), intercept, dtype=float)
                for design, coef in zip(designs, coefs):
                    prediction += design @ coef

                for index, (design, block) in enumerate(zip(designs, self.blocks)):
                    base = prediction - design @ coefs[index]
                    updated = _fit_block(
                        y=y,
                        base=base,
                        design=design,
                        alpha=alpha,
                        penalty=block.penalty,
                        penalty_weight=self.smoothness,
                        smoother_strength=block.smoother_strength,
                        rng=rng,
                        max_iter=self.gsa_iterations,
                        initial_theta=coefs[index],
                    )
                    prediction = base + design @ updated
                    coefs[index] = updated

            self.intercepts[alpha] = intercept
            self.coefficients[alpha] = coefs
        return self

    def calibrate(self, frame, target: np.ndarray) -> "QuantileAdditiveModel":
        """Apply conformal log-space quantile offsets from out-of-sample residuals."""
        y_raw = np.maximum(np.asarray(target, dtype=float), 0.0)
        if len(y_raw) < 10:
            return self

        y_target = np.log1p(y_raw) if self.use_log_target else y_raw
        raw_preds = self._raw_linear_predictions(frame)
        n = len(y_target)
        for index, alpha in enumerate(self.quantiles):
            residuals = y_target - raw_preds[:, index]
            if alpha >= 0.8:
                level = min(0.99, alpha * (1.0 + 1.0 / n))
                self.calibrations[alpha] = max(0.0, float(np.quantile(residuals, level)))
            elif alpha <= 0.2:
                level = max(0.01, alpha * (1.0 - 1.0 / n))
                self.calibrations[alpha] = min(0.0, float(np.quantile(residuals, level)))
            else:
                self.calibrations[alpha] = float(np.quantile(residuals, alpha)) * 0.5
        return self

    def predict_quantiles(self, frame) -> np.ndarray:
        """Return sorted nonnegative predictions in configured quantile order."""
        raw_preds = self._raw_linear_predictions(frame)
        columns = []
        for index, alpha in enumerate(self.quantiles):
            pred = raw_preds[:, index] + self.calibrations.get(alpha, 0.0)
            if self.use_log_target:
                pred = np.expm1(np.clip(pred, 0.0, self._log_cap))
            columns.append(np.maximum(pred, 0.0))
        return np.sort(np.column_stack(columns), axis=1)
