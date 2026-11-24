import os
import json
from pathlib import Path
from typing import Optional, Dict, Any
from fastapi import FastAPI, Depends, File, UploadFile, Form, HTTPException
from fastapi.middleware.cors import CORSMiddleware
import numpy as np
import pandas as pd
from pydantic import BaseModel
from sqlalchemy.orm import Session

try:
    from database import get_db
    from models import RestockOrder
    from dataset_manager import get_active_data_dir, get_active_mode, set_active_mode
    from ingest import preview_csv_data, process_pos_csv
except ImportError:
    from bkend.database import get_db
    from bkend.models import RestockOrder
    from bkend.dataset_manager import get_active_data_dir, get_active_mode, set_active_mode
    from bkend.ingest import preview_csv_data, process_pos_csv

class RestockOrderCreate(BaseModel):
    product_id: str
    product_name: str
    quantity: int

class DatasetSwitchRequest(BaseModel):
    mode: str

# ==========================================
# FASTAPI APPLICATION
# ==========================================

app = FastAPI(
    title="StockAI ML API",
    description="Demand Forecasting and Smart Restocking API with Multi-POS CSV Ingestion",
    version="1.1.0"
)

# ==========================================
# CORS CONFIGURATION
# ==========================================

app.add_middleware(
    CORSMiddleware,
    allow_origins=["*"],
    allow_credentials=False,
    allow_methods=["*"],
    allow_headers=["*"],
)

BASE_DIR = Path(__file__).resolve().parent

# ==========================================
# ROOT ENDPOINT
# ==========================================

@app.get("/")
def root():
    return {
        "message": "StockAI ML API is running",
        "status": "success",
        "active_dataset": get_active_mode()
    }

# ==========================================
# DATASET MANAGEMENT ENDPOINTS
# ==========================================

@app.get("/api/dataset/status")
@app.get("/dataset/status")
def get_dataset_status():
    """Return current dataset mode, store name, and metadata."""
    return get_active_mode()

@app.post("/api/dataset/switch")
@app.post("/dataset/switch")
def switch_dataset(req: DatasetSwitchRequest):
    """Switch active store between 'demo' and 'user'."""
    try:
        new_mode = set_active_mode(req.mode)
        return {"status": "success", "dataset": new_mode}
    except Exception as e:
        raise HTTPException(status_code=400, detail=str(e))

@app.post("/api/dataset/reset-demo")
@app.post("/dataset/reset-demo")
def reset_to_demo():
    """Convenience endpoint to revert active store back to the seasonal demo catalog."""
    new_mode = set_active_mode("demo")
    return {"status": "success", "message": "Reverted to Demo Store catalog", "dataset": new_mode}

# ==========================================
# CSV UPLOAD & POS INGESTION ENDPOINTS
# ==========================================

@app.post("/api/upload/preview")
@app.post("/upload/preview")
async def preview_upload(file: UploadFile = File(...)):
    """Parse CSV headers, suggest mappings, and return preview rows."""
    if not file.filename.lower().endswith((".csv", ".txt")):
        raise HTTPException(status_code=400, detail="Only CSV files are supported.")
    
    contents = await file.read()
    try:
        preview = preview_csv_data(contents)
        return preview
    except Exception as e:
        raise HTTPException(status_code=400, detail=f"Failed to parse CSV preview: {str(e)}")

@app.post("/api/upload/process")
@app.post("/upload/process")
async def process_upload(
    file: UploadFile = File(...),
    date_col: str = Form(...),
    product_col: str = Form(...),
    quantity_col: str = Form(...),
    price_col: Optional[str] = Form(None),
    store_name: Optional[str] = Form("My POS Store"),
):
    """
    Ingest user POS CSV, aggregate daily demand, auto-generate catalog,
    and retrain the forecasting models.
    """
    contents = await file.read()
    mapping = {
        "date_col": date_col,
        "product_col": product_col,
        "quantity_col": quantity_col,
        "price_col": price_col if price_col and price_col.strip() != "" else None,
    }

    try:
        result = process_pos_csv(
            file_bytes=contents,
            mapping=mapping,
            store_name=store_name or "My POS Store"
        )
        return result
    except Exception as e:
        raise HTTPException(status_code=400, detail=f"Ingestion failed: {str(e)}")

# ==========================================
# FORECAST ENDPOINT
# ==========================================

@app.get("/forecast")
def get_forecast(product_id: Optional[str] = None):
    """Return ML-generated demand forecasts for active dataset."""
    data_dir = get_active_data_dir()
    forecast_file = data_dir / "forecast.csv"

    if not forecast_file.exists():
        return {"error": "Forecast file not found. Ingest data or run forecast.py first."}

    df = pd.read_csv(forecast_file)
    if product_id:
        df = df[df["product_id"] == product_id]

    df = df.replace({np.nan: None})
    return df.to_dict(orient="records")

@app.get("/forecast/timeline")
def get_forecast_timeline(
    product_id: Optional[str] = None,
    year: Optional[str] = None,
    month: Optional[str] = None,
):
    """Return timeline with actual sales, predicted demand, and forecast ranges."""
    data_dir = get_active_data_dir()
    timeline_file = data_dir / "forecast_timeline.csv"

    if not timeline_file.exists():
        return {"error": "Forecast timeline file not found."}

    df = pd.read_csv(timeline_file)

    if product_id:
        df = df[df["product_id"] == product_id]

    if year and year.lower() != "all":
        df["_dt"] = pd.to_datetime(df["date"])
        df = df[df["_dt"].dt.year == int(year)]
        df = df.drop(columns=["_dt"])

    if month and month.lower() != "all":
        df["_dt"] = pd.to_datetime(df["date"])
        df = df[df["_dt"].dt.month == int(month)]
        df = df.drop(columns=["_dt"])

    df = df.replace({np.nan: None})
    return df.to_dict(orient="records")

# ==========================================
# MODEL METRICS ENDPOINT
# ==========================================

@app.get("/metrics")
def get_metrics():
    """Return real ML model evaluation metrics."""
    data_dir = get_active_data_dir()
    metrics_file = data_dir / "forecast_metrics.csv"

    if not metrics_file.exists():
        return {"error": "Forecast metrics file not found."}

    df = pd.read_csv(metrics_file)
    return df.to_dict(orient="records")

# ==========================================
# RESTOCK ENDPOINT
# ==========================================

@app.get("/restock")
def get_restock_recommendations():
    """Return smart restocking recommendations."""
    data_dir = get_active_data_dir()
    restock_file = data_dir / "restock_recommendations.csv"

    if not restock_file.exists():
        return {"error": "Restock file not found."}

    df = pd.read_csv(restock_file)
    return df.to_dict(orient="records")

# ==========================================
# PRODUCTS / INVENTORY ENDPOINT
# ==========================================

@app.get("/products")
def get_products():
    """Return real inventory data for active dataset."""
    data_dir = get_active_data_dir()
    inventory_file = data_dir / "inventory.csv"

    if not inventory_file.exists():
        return {"error": "Inventory file not found."}

    df = pd.read_csv(inventory_file)
    return df.to_dict(orient="records")

@app.post("/restock-orders")
def create_restock_order(
    order: RestockOrderCreate,
    db: Session = Depends(get_db),
):
    new_order = RestockOrder(
        product_id=order.product_id,
        product_name=order.product_name,
        quantity=order.quantity,
        status="pending",
    )

    db.add(new_order)
    db.commit()
    db.refresh(new_order)

    return {
        "id": new_order.id,
        "product_id": new_order.product_id,
        "product_name": new_order.product_name,
        "quantity": new_order.quantity,
        "status": new_order.status,
        "created_at": new_order.created_at,
    }

@app.get("/restock-orders")
def get_restock_orders(
    db: Session = Depends(get_db),
):
    orders = (
        db.query(RestockOrder)
        .order_by(RestockOrder.created_at.desc())
        .all()
    )

    return [
        {
            "id": order.id,
            "product_id": order.product_id,
            "product_name": order.product_name,
            "quantity": order.quantity,
            "status": order.status,
            "created_at": order.created_at,
        }
        for order in orders
    ]

# ==========================================
# SALES ENDPOINT
# ==========================================

@app.get("/sales")
def get_sales():
    """Return real historical sales data for active dataset."""
    data_dir = get_active_data_dir()
    sales_file = data_dir / "sales.csv"
    inventory_file = data_dir / "inventory.csv"

    if not sales_file.exists():
        return {"error": "Sales file not found."}

    sales = pd.read_csv(sales_file)
    sales["date"] = pd.to_datetime(sales["date"])

    if inventory_file.exists():
        inventory = pd.read_csv(inventory_file)
        if "unit_price" in inventory.columns:
            sales = sales.merge(
                inventory[["product_id", "unit_price"]],
                on="product_id",
                how="left",
                suffixes=("", "_inv")
            )
            if "unit_price_inv" in sales.columns:
                sales["unit_price"] = sales["unit_price"].fillna(sales["unit_price_inv"])
                sales = sales.drop(columns=["unit_price_inv"])

    if "unit_price" not in sales.columns:
        sales["unit_price"] = 100.0

    sales["value"] = sales["quantity_sold"] * sales["unit_price"].fillna(100.0)
    sales = sales.sort_values("date", ascending=False)

    return [
        {
            "id": index + 1,
            "product": row["product_name"],
            "qty": int(row["quantity_sold"]),
            "value": f"₹{row['value']:,.0f}",
            "when": row["date"].strftime("%d %b %Y"),
        }
        for index, row in sales.head(1000).iterrows()
    ]


if __name__ == "__main__":
    import uvicorn
    port = int(os.environ.get("PORT", 8000))
    uvicorn.run("app:app", host="0.0.0.0", port=port, reload=True)
