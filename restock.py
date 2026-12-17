"""Inventory replenishment recommendations from median and upper demand quantiles."""

from pathlib import Path
from typing import Dict, Optional

import numpy as np
import pandas as pd

try:
    from dataset_manager import get_active_data_dir
except ImportError:
    from bkend.dataset_manager import get_active_data_dir

BASE_DIR = Path(__file__).resolve().parent
ROOT_DATA_DIR = BASE_DIR / "data"
Z_90 = 1.2816


def run_restock_pipeline(data_dir: Optional[Path] = None) -> Dict[str, object]:
    """Combine Q90 lead-time demand with validation error floors for safety stock and ROP."""
    if data_dir is None:
        data_dir = get_active_data_dir()

    inventory_path = data_dir / "inventory.csv"
    forecast_path = data_dir / "forecast.csv"
    metrics_path = data_dir / "forecast_metrics.csv"
    if not inventory_path.exists() or not forecast_path.exists():
        raise FileNotFoundError(f"Missing inventory or forecast file in {data_dir}")

    inventory = pd.read_csv(inventory_path)
    forecast = pd.read_csv(forecast_path)
    forecast["date"] = pd.to_datetime(forecast["date"])
    forecast = forecast.sort_values("date")

    std_error_map: Dict[str, float] = {}
    if metrics_path.exists():
        metrics_df = pd.read_csv(metrics_path)
        for _, mrow in metrics_df.iterrows():
            err = float(mrow.get("std_error", 0.0) or 0.0)
            if err <= 0.0:
                err = float(mrow.get("rmse", 0.0) or 0.0)
            std_error_map[str(mrow["product_id"])] = max(0.0, err)

    median_col = "quantile_50" if "quantile_50" in forecast else "predicted_demand"
    upper_col = "quantile_90" if "quantile_90" in forecast else "range_high"

    def horizon_sums(product_id: str, days: int) -> tuple[float, float]:
        rows = forecast[forecast["product_id"] == product_id].head(max(days, 1))
        median = float(rows[median_col].sum())
        upper = float(rows[upper_col].sum())
        return median, upper

    median_demand = []
    upper_demand = []
    safety_stocks = []
    reorder_points = []
    weekly_demand = []

    for _, row in inventory.iterrows():
        pid = str(row["product_id"])
        lead_days = max(1, int(row.get("supplier_lead_time_days", 7)))
        median, upper = horizon_sums(pid, lead_days)
        quantile_buffer = max(0.0, upper - median)
        sigma_floor = Z_90 * float(np.sqrt(lead_days)) * std_error_map.get(pid, 0.0)
        safety = int(np.ceil(max(quantile_buffer, sigma_floor)))

        median_demand.append(median)
        upper_demand.append(upper)
        safety_stocks.append(safety)
        reorder_points.append(round(median + safety, 1))

        week_median, week_upper = horizon_sums(pid, 7)
        weekly_demand.append((week_median, week_upper))

    inventory["lead_time_demand"] = np.round(median_demand, 1)
    inventory["lead_time_demand_q90"] = np.round(upper_demand, 1)
    inventory["safety_stock"] = safety_stocks
    inventory["predicted_7_day_demand"] = np.round([pair[0] for pair in weekly_demand], 1)
    inventory["predicted_7_day_demand_q90"] = np.round([pair[1] for pair in weekly_demand], 1)

    if "current_stock" not in inventory:
        inventory["current_stock"] = 15
    inventory["reorder_point"] = reorder_points
    if "reorder_level" not in inventory:
        inventory["reorder_level"] = inventory["reorder_point"]
    inventory["recommended_order"] = np.maximum(
        0, np.ceil(inventory["reorder_point"] - inventory["current_stock"])
    ).astype(int)

    def status(row) -> str:
        if row["current_stock"] <= row["safety_stock"]:
            return "Critical"
        if row["current_stock"] <= row["reorder_point"]:
            return "Restock"
        return "Healthy"

    inventory["status"] = inventory.apply(status, axis=1)
    inventory.to_csv(data_dir / "restock_recommendations.csv", index=False)
    if data_dir != ROOT_DATA_DIR:
        inventory.to_csv(ROOT_DATA_DIR / "restock_recommendations.csv", index=False)

    return {
        "status": "success",
        "total_recommendations": len(inventory),
        "critical_count": int((inventory["status"] == "Critical").sum()),
        "restock_count": int((inventory["status"] == "Restock").sum()),
        "healthy_count": int((inventory["status"] == "Healthy").sum()),
    }


if __name__ == "__main__":
    print("Restock completed:", run_restock_pipeline())
