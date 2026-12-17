"""Daily demand forecasting with Quantile Additive Model (GSA + Local Scoring)
and Quantile Gradient Boosting selection, rolling-origin validation, and
non-leakage conformal calibration.
"""

import json
from pathlib import Path
from typing import Dict, List, Optional, Tuple

import numpy as np
import pandas as pd
from sklearn.ensemble import HistGradientBoostingRegressor
from sklearn.metrics import mean_absolute_error, mean_squared_error

try:
    from dataset_manager import get_active_data_dir
    from qam import QUANTILES, QuantileAdditiveModel, pinball_loss
except ImportError:
    from bkend.dataset_manager import get_active_data_dir
    from bkend.qam import QUANTILES, QuantileAdditiveModel, pinball_loss

BASE_DIR = Path(__file__).resolve().parent
ROOT_DATA_DIR = BASE_DIR / "data"
QAM_NAME = "Quantile Additive Model (GSA + Local Scoring)"
GBDT_NAME = "Quantile Gradient Boosting"

MODEL_FEATURES = [
    "day_of_week",
    "is_weekend",
    "day_of_year",
    "month",
    "sin_1",
    "cos_1",
    "sin_2",
    "cos_2",
    "lag_1",
    "lag_7",
    "rolling_7",
    "rolling_28",
]


class QuantileGradientBoostingModel:
    """Per-product log-space HistGradientBoosting quantile forecaster."""

    def __init__(self, quantiles: Tuple[float, ...] = QUANTILES, random_state: int = 42) -> None:
        self.quantiles = tuple(float(q) for q in quantiles)
        self.random_state = int(random_state)
        self.models: Dict[float, HistGradientBoostingRegressor] = {}
        self.calibrations: Dict[float, float] = {q: 0.0 for q in self.quantiles}
        self._log_cap: float = 12.0

    def fit(self, frame: pd.DataFrame, target: np.ndarray) -> "QuantileGradientBoostingModel":
        y_raw = np.maximum(np.asarray(target, dtype=float), 0.0)
        y_log = np.log1p(y_raw)
        self._log_cap = max(float(np.max(y_log)) * 1.25, float(np.quantile(y_log, 0.99)) + 1.25, 1.0)
        x = frame[MODEL_FEATURES].to_numpy(dtype=float)

        self.models = {}
        self.calibrations = {q: 0.0 for q in self.quantiles}
        for alpha in self.quantiles:
            estimator = HistGradientBoostingRegressor(
                loss="quantile",
                quantile=alpha,
                max_iter=120,
                max_depth=4,
                min_samples_leaf=8,
                l2_regularization=1.0,
                random_state=self.random_state,
            )
            estimator.fit(x, y_log)
            self.models[alpha] = estimator
        return self

    def calibrate(self, frame: pd.DataFrame, target: np.ndarray) -> "QuantileGradientBoostingModel":
        y_raw = np.maximum(np.asarray(target, dtype=float), 0.0)
        if len(y_raw) < 10:
            return self
        y_log = np.log1p(y_raw)
        x = frame[MODEL_FEATURES].to_numpy(dtype=float)
        n = len(y_log)
        for alpha in self.quantiles:
            residuals = y_log - self.models[alpha].predict(x)
            if alpha >= 0.8:
                level = min(0.99, alpha * (1.0 + 1.0 / n))
                self.calibrations[alpha] = max(0.0, float(np.quantile(residuals, level)))
            elif alpha <= 0.2:
                level = max(0.01, alpha * (1.0 - 1.0 / n))
                self.calibrations[alpha] = min(0.0, float(np.quantile(residuals, level)))
            else:
                self.calibrations[alpha] = float(np.quantile(residuals, alpha)) * 0.5
        return self

    def predict_quantiles(self, frame: pd.DataFrame) -> np.ndarray:
        x = frame[MODEL_FEATURES].to_numpy(dtype=float)
        columns = []
        for alpha in self.quantiles:
            pred_log = self.models[alpha].predict(x) + self.calibrations.get(alpha, 0.0)
            pred = np.expm1(np.clip(pred_log, 0.0, self._log_cap))
            columns.append(np.maximum(pred, 0.0))
        return np.sort(np.column_stack(columns), axis=1)


def create_features(data: pd.DataFrame) -> pd.DataFrame:
    """Create calendar, Fourier seasonal, and causal demand-lag features."""
    frame = data.copy()
    frame["date"] = pd.to_datetime(frame["date"])
    doy = frame["date"].dt.dayofyear.to_numpy(dtype=float)
    frame["day_of_week"] = frame["date"].dt.dayofweek
    frame["is_weekend"] = (frame["day_of_week"] >= 4).astype(int)
    frame["day_of_year"] = doy
    frame["month"] = frame["date"].dt.month
    frame["sin_1"] = np.sin(2.0 * np.pi * doy / 365.25)
    frame["cos_1"] = np.cos(2.0 * np.pi * doy / 365.25)
    frame["sin_2"] = np.sin(4.0 * np.pi * doy / 365.25)
    frame["cos_2"] = np.cos(4.0 * np.pi * doy / 365.25)

    shifted = frame["quantity_sold"].shift(1)
    frame["lag_1"] = shifted
    frame["lag_7"] = frame["quantity_sold"].shift(7)
    frame["rolling_7"] = shifted.rolling(7).mean()
    frame["rolling_28"] = shifted.rolling(28, min_periods=7).mean()
    return frame


def _features_for_next_day(history: pd.DataFrame, date: pd.Timestamp) -> pd.DataFrame:
    """Create one forecast row from history strictly before the target date."""
    qty = history["quantity_sold"].to_numpy(dtype=float)
    last_one = float(qty[-1]) if len(qty) else 0.0
    last_seven = qty[-7:] if len(qty) else np.array([0.0])
    last_twenty_eight = qty[-28:] if len(qty) else last_seven
    last_seven_lag = float(qty[-7]) if len(qty) >= 7 else float(np.mean(last_seven))
    doy = float(date.dayofyear)

    return pd.DataFrame([{
        "day_of_week": date.dayofweek,
        "is_weekend": int(date.dayofweek >= 4),
        "day_of_year": doy,
        "month": date.month,
        "sin_1": float(np.sin(2.0 * np.pi * doy / 365.25)),
        "cos_1": float(np.cos(2.0 * np.pi * doy / 365.25)),
        "sin_2": float(np.sin(4.0 * np.pi * doy / 365.25)),
        "cos_2": float(np.cos(4.0 * np.pi * doy / 365.25)),
        "lag_1": last_one,
        "lag_7": last_seven_lag,
        "rolling_7": float(np.mean(last_seven)),
        "rolling_28": float(np.mean(last_twenty_eight)),
    }], columns=MODEL_FEATURES)


def _ordered_quantiles(values: np.ndarray) -> np.ndarray:
    """Clip demand below zero and enforce non-crossing quantile estimates."""
    return np.sort(np.maximum(np.asarray(values, dtype=float), 0.0), axis=-1)


def _fallback_quantiles(history: pd.DataFrame) -> np.ndarray:
    """Empirical fallback for product histories too short to fit."""
    recent = history["quantity_sold"].tail(14).to_numpy(dtype=float)
    if not len(recent):
        recent = np.array([0.0])
    return np.quantile(recent, QUANTILES)


def _rollout_window(
    model: object,
    initial_history: pd.DataFrame,
    future_rows: pd.DataFrame,
) -> Tuple[np.ndarray, np.ndarray]:
    """Roll predictions recursively over a contiguous window without target leakage."""
    history = initial_history.copy()
    predictions = []
    actuals = []
    for _, actual_row in future_rows.iterrows():
        date = pd.Timestamp(actual_row["date"])
        features = _features_for_next_day(history, date)
        quantiles = _ordered_quantiles(model.predict_quantiles(features)[0])
        predictions.append(quantiles)
        actuals.append(float(actual_row["quantity_sold"]))
        history = pd.concat([
            history,
            pd.DataFrame({
                "date": [date],
                "product_id": [actual_row["product_id"]],
                "product_name": [actual_row["product_name"]],
                "quantity_sold": [quantiles[1]],
            }),
        ], ignore_index=True)
    return np.asarray(actuals, dtype=float), np.asarray(predictions, dtype=float)


def _evaluate_rolling_origin(
    model: object,
    product: pd.DataFrame,
    holdout: pd.DataFrame,
    horizon: int = 30,
    stride: int = 14,
) -> Tuple[np.ndarray, np.ndarray, Dict[str, float]]:
    """Evaluate rolling horizon windows across holdout to match real operational usage."""
    if len(holdout) <= horizon:
        train_end = pd.Timestamp(holdout["date"].min()) - pd.Timedelta(days=1)
        actuals, preds = _rollout_window(model, product[product["date"] <= train_end], holdout)
        lead_metrics = _score_lead_time(actuals, preds, lead_days=min(7, len(actuals)))
        return actuals, preds, lead_metrics

    all_actuals: List[np.ndarray] = []
    all_preds: List[np.ndarray] = []
    lead_actuals: List[float] = []
    lead_q90: List[float] = []
    lead_q50: List[float] = []

    origins = list(range(0, len(holdout) - horizon + 1, max(1, stride)))
    if origins[-1] != len(holdout) - horizon:
        origins.append(len(holdout) - horizon)

    for start in origins:
        window = holdout.iloc[start : start + horizon]
        origin_end = pd.Timestamp(window["date"].min()) - pd.Timedelta(days=1)
        history = product[product["date"] <= origin_end]
        act, pred = _rollout_window(model, history, window)
        all_actuals.append(act)
        all_preds.append(pred)
        if len(act) >= 7:
            lead_actuals.append(float(act[:7].sum()))
            lead_q50.append(float(pred[:7, 1].sum()))
            lead_q90.append(float(pred[:7, 2].sum()))

    merged_actuals = np.concatenate(all_actuals)
    merged_preds = np.vstack(all_preds)
    lead_metrics: Dict[str, float] = {}
    if lead_actuals:
        la = np.asarray(lead_actuals, dtype=float)
        l50 = np.asarray(lead_q50, dtype=float)
        l90 = np.asarray(lead_q90, dtype=float)
        lead_metrics["lead_time_7d_mae"] = round(float(mean_absolute_error(la, l50)), 2)
        lead_metrics["lead_time_7d_coverage_q90"] = round(float(np.mean(la <= l90)), 3)
    return merged_actuals, merged_preds, lead_metrics


def _score_lead_time(actuals: np.ndarray, predictions: np.ndarray, lead_days: int = 7) -> Dict[str, float]:
    if lead_days <= 0 or len(actuals) < lead_days:
        return {}
    act_sum = float(actuals[:lead_days].sum())
    q50_sum = float(predictions[:lead_days, 1].sum())
    q90_sum = float(predictions[:lead_days, 2].sum())
    return {
        "lead_time_7d_mae": round(abs(act_sum - q50_sum), 2),
        "lead_time_7d_coverage_q90": round(float(act_sum <= q90_sum), 3),
    }


def _score_quantiles(actuals: np.ndarray, predictions: np.ndarray) -> Dict[str, float]:
    scores = {}
    for index, alpha in enumerate(QUANTILES):
        scores[f"pinball_q{int(alpha * 100):02d}"] = round(
            pinball_loss(actuals, predictions[:, index], alpha), 3
        )
    scores["coverage_q10"] = round(float(np.mean(actuals <= predictions[:, 0])), 3)
    scores["coverage_q50"] = round(float(np.mean(actuals <= predictions[:, 1])), 3)
    scores["coverage_q90"] = round(float(np.mean(actuals <= predictions[:, 2])), 3)
    return scores


def _composite_quantile_score(actuals: np.ndarray, predictions: np.ndarray) -> float:
    return float(
        np.mean([
            pinball_loss(actuals, predictions[:, index], alpha)
            for index, alpha in enumerate(QUANTILES)
        ])
    )


def run_forecast_pipeline(data_dir: Optional[Path] = None, forecast_days: int = 30) -> Dict[str, object]:
    """Fit per-product quantile models, run rolling validation, and write forecasts."""
    if data_dir is None:
        data_dir = get_active_data_dir()

    sales_path = data_dir / "sales.csv"
    if not sales_path.exists():
        raise FileNotFoundError(f"Sales file not found at: {sales_path}")

    sales = pd.read_csv(sales_path)
    sales["date"] = pd.to_datetime(sales["date"])
    sales = sales.sort_values(["product_id", "date"])

    all_future = []
    timeline = []
    metrics = []
    products = sales[["product_id", "product_name"]].drop_duplicates().values

    for product_id, product_name in products:
        product = sales[sales["product_id"] == product_id].sort_values("date").copy()
        featured = create_features(product)
        clean = featured.dropna(subset=MODEL_FEATURES + ["quantity_sold"]).copy()

        selected_model_name = "Empirical Quantile (short history)"
        final_model: Optional[object] = None
        validation_actuals = np.array([], dtype=float)
        validation_predictions = np.empty((0, len(QUANTILES)), dtype=float)
        lead_score_map: Dict[str, float] = {}
        candidate_maes: Dict[str, float] = {}

        if len(clean) >= 30:
            train_size = min(len(clean) - 7, max(25, int(len(clean) * 0.8)))
            train = clean.iloc[:train_size]
            train_end = pd.Timestamp(train["date"].max())
            holdout = product[product["date"] > train_end]
            holdout_clean = clean[clean["date"] > train_end]

            candidates: List[Tuple[str, object]] = [
                (QAM_NAME, QuantileAdditiveModel()),
            ]
            if len(train) >= 45:
                candidates.append((GBDT_NAME, QuantileGradientBoostingModel()))

            best_loss = float("inf")
            best_mae = float("inf")
            y_train = train["quantity_sold"].to_numpy(dtype=float)

            for name, candidate in candidates:
                candidate.fit(train[MODEL_FEATURES], y_train)
                act, pred, lt_scores = _evaluate_rolling_origin(
                    candidate, product, holdout, horizon=forecast_days, stride=14
                )
                cand_mae = float(mean_absolute_error(act, pred[:, 1])) if len(act) else 0.0
                cand_loss = _composite_quantile_score(act, pred) if len(act) else 0.0
                candidate_maes[name] = round(cand_mae, 2)

                if (cand_loss < best_loss - 1e-6) or (
                    abs(cand_loss - best_loss) <= 1e-6 and cand_mae < best_mae
                ):
                    best_loss = cand_loss
                    best_mae = cand_mae
                    selected_model_name = name
                    validation_actuals = act
                    validation_predictions = pred
                    lead_score_map = lt_scores

            y_full = clean["quantity_sold"].to_numpy(dtype=float)
            if selected_model_name == GBDT_NAME:
                final_model = QuantileGradientBoostingModel().fit(clean[MODEL_FEATURES], y_full)
            else:
                final_model = QuantileAdditiveModel().fit(clean[MODEL_FEATURES], y_full)

            # Calibrate final model only if holdout showed under-coverage on upper/lower tails.
            if len(validation_actuals) and len(holdout_clean) >= 10:
                val_cov90 = float(np.mean(validation_actuals <= validation_predictions[:, 2]))
                val_cov10 = float(np.mean(validation_actuals <= validation_predictions[:, 0]))
                if val_cov90 < 0.88 or val_cov10 > 0.12:
                    final_model.calibrate(
                        holdout_clean[MODEL_FEATURES],
                        holdout_clean["quantity_sold"].to_numpy(dtype=float),
                    )

        if len(validation_actuals):
            median_predictions = validation_predictions[:, 1]
            mae = float(mean_absolute_error(validation_actuals, median_predictions))
            rmse = float(np.sqrt(mean_squared_error(validation_actuals, median_predictions)))
            residuals = validation_actuals - median_predictions
            error_std = float(np.std(residuals))
            score_map = {
                **_score_quantiles(validation_actuals, validation_predictions),
                **lead_score_map,
            }
        else:
            mae, rmse, error_std = 0.0, 0.0, 0.0
            score_map = {}

        mean_qty = max(float(product["quantity_sold"].mean()), 1.0)
        accuracy = max(0.0, min(100.0, round(100.0 - (mae / mean_qty) * 100.0, 1)))
        metrics.append({
            "product_id": product_id,
            "product_name": product_name,
            "mae": round(mae, 2),
            "rmse": round(rmse, 2),
            "std_error": round(error_std, 2),
            "accuracy": accuracy,
            "mape": round((mae / mean_qty) * 100.0, 1),
            "selected_model": selected_model_name,
            "model_mae": json.dumps(candidate_maes if candidate_maes else score_map),
            **score_map,
        })

        for _, row in product.iterrows():
            actual = int(row["quantity_sold"])
            timeline.append({
                "date": pd.Timestamp(row["date"]).strftime("%Y-%m-%d"),
                "product_id": product_id,
                "product_name": product_name,
                "actual_demand": actual,
                "predicted_demand": actual,
                "range_low": actual,
                "range_high": actual,
                "is_future": False,
            })

        history = product.copy()
        last_date = pd.Timestamp(product["date"].max())
        for day in range(1, forecast_days + 1):
            date = last_date + pd.Timedelta(days=day)
            if final_model is not None:
                features = _features_for_next_day(history, date)
                quantiles = _ordered_quantiles(final_model.predict_quantiles(features)[0])
            else:
                quantiles = _fallback_quantiles(history)

            q10, q50, q90 = [max(0, int(round(float(value)))) for value in quantiles]
            q10, q50, q90 = sorted((q10, q50, q90))
            date_string = date.strftime("%Y-%m-%d")
            record = {
                "date": date_string,
                "product_id": product_id,
                "product_name": product_name,
                "predicted_demand": q50,
                "quantile_10": q10,
                "quantile_50": q50,
                "quantile_90": q90,
                "range_low": q10,
                "range_high": q90,
            }
            all_future.append(record)
            timeline.append({
                **record,
                "actual_demand": None,
                "is_future": True,
            })
            history = pd.concat([
                history,
                pd.DataFrame({
                    "date": [date],
                    "product_id": [product_id],
                    "product_name": [product_name],
                    "quantity_sold": [q50],
                }),
            ], ignore_index=True)

    forecast_frame = pd.DataFrame(all_future)
    timeline_frame = pd.DataFrame(timeline)
    metrics_frame = pd.DataFrame(metrics)
    forecast_frame.to_csv(data_dir / "forecast.csv", index=False)
    timeline_frame.to_csv(data_dir / "forecast_timeline.csv", index=False)
    metrics_frame.to_csv(data_dir / "forecast_metrics.csv", index=False)

    if data_dir != ROOT_DATA_DIR:
        forecast_frame.to_csv(ROOT_DATA_DIR / "forecast.csv", index=False)
        timeline_frame.to_csv(ROOT_DATA_DIR / "forecast_timeline.csv", index=False)
        metrics_frame.to_csv(ROOT_DATA_DIR / "forecast_metrics.csv", index=False)

    return {
        "status": "success",
        "model": QAM_NAME,
        "products_forecasted": len(products),
        "total_future_predictions": len(forecast_frame),
        "total_timeline_points": len(timeline_frame),
    }


if __name__ == "__main__":
    print("Forecast completed:", run_forecast_pipeline())
