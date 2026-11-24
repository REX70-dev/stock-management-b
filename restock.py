import pandas as pd
from pathlib import Path
from typing import Optional, Dict, Any

BASE_DIR = Path(__file__).resolve().parent
ROOT_DATA_DIR = BASE_DIR / "data"

try:
    from dataset_manager import get_active_data_dir
except ImportError:
    from bkend.dataset_manager import get_active_data_dir

def run_restock_pipeline(data_dir: Optional[Path] = None) -> Dict[str, Any]:
    """Calculate lead-time demand, dynamic reorder points, and restock recommendations."""
    if data_dir is None:
        data_dir = get_active_data_dir()

    inventory_path = data_dir / "inventory.csv"
    forecast_path = data_dir / "forecast.csv"

    if not inventory_path.exists() or not forecast_path.exists():
        raise FileNotFoundError(f"Missing inventory or forecast file in {data_dir}")

    inventory = pd.read_csv(inventory_path)
    forecast = pd.read_csv(forecast_path)
    forecast["date"] = pd.to_datetime(forecast["date"])

    # 1. 7-Day Demand
    seven_day_demand = (
        forecast
        .sort_values("date")
        .groupby(["product_id", "product_name"])
        .head(7)
        .groupby(["product_id", "product_name"])["predicted_demand"]
        .sum()
        .reset_index()
        .rename(columns={"predicted_demand": "predicted_7_day_demand"})
    )

    # 2. Supplier Lead-Time Demand
    def calculate_lead_time_demand(row):
        product_forecast = (
            forecast[forecast["product_id"] == row["product_id"]]
            .sort_values("date")
        )
        lead_time_days = int(row.get("supplier_lead_time_days", 7))
        return product_forecast.head(lead_time_days)["predicted_demand"].sum()

    inventory["lead_time_demand"] = inventory.apply(calculate_lead_time_demand, axis=1)

    # 3. Merge & Reorder Metrics
    result = inventory.merge(
        seven_day_demand,
        on=["product_id", "product_name"],
        how="left"
    )

    if "safety_stock" not in result.columns:
        result["safety_stock"] = (result["lead_time_demand"] * 0.3).round().astype(int) + 2

    if "current_stock" not in result.columns:
        result["current_stock"] = 15

    result["reorder_point"] = result["lead_time_demand"] + result["safety_stock"]
    result["recommended_order"] = (
        result["reorder_point"] - result["current_stock"]
    ).clip(lower=0).round().astype(int)

    # 4. Determine Status
    def get_status(row):
        if row["current_stock"] <= row["safety_stock"]:
            return "Critical"
        elif row["current_stock"] <= row["reorder_point"]:
            return "Restock"
        else:
            return "Healthy"

    result["status"] = result.apply(get_status, axis=1)

    result["lead_time_demand"] = result["lead_time_demand"].round(1)
    result["predicted_7_day_demand"] = result["predicted_7_day_demand"].round(1)
    result["reorder_point"] = result["reorder_point"].round(1)

    # Save to data_dir
    result.to_csv(data_dir / "restock_recommendations.csv", index=False)
    if data_dir != ROOT_DATA_DIR:
        result.to_csv(ROOT_DATA_DIR / "restock_recommendations.csv", index=False)

    return {
        "status": "success",
        "total_recommendations": len(result),
        "critical_count": int((result["status"] == "Critical").sum()),
        "restock_count": int((result["status"] == "Restock").sum()),
        "healthy_count": int((result["status"] == "Healthy").sum())
    }

if __name__ == "__main__":
    res = run_restock_pipeline()
    print("Restock completed:", res)
