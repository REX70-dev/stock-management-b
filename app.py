import os
import json
import ast
from pathlib import Path
from typing import Optional, Dict, Any, Literal
from fastapi import FastAPI, Depends, File, UploadFile, Form, HTTPException
from fastapi.middleware.cors import CORSMiddleware
import numpy as np
import pandas as pd
from pydantic import BaseModel, Field
from sqlalchemy import inspect, text
from sqlalchemy.orm import Session

try:
    from database import Base, engine, get_db
    from models import AppSettings, HiddenInventoryProduct, InventoryProduct, RestockOrder, StockMovement
    from dataset_manager import get_active_data_dir, get_active_mode, set_active_mode
    from ingest import preview_csv_data, process_pos_csv
except ImportError:
    from bkend.database import Base, engine, get_db
    from bkend.models import AppSettings, HiddenInventoryProduct, InventoryProduct, RestockOrder, StockMovement
    from bkend.dataset_manager import get_active_data_dir, get_active_mode, set_active_mode
    from bkend.ingest import preview_csv_data, process_pos_csv

class RestockOrderCreate(BaseModel):
    product_id: str
    product_name: str
    quantity: int

class DatasetSwitchRequest(BaseModel):
    mode: str


class InventoryProductInput(BaseModel):
    product_id: str
    product_name: str
    category: str = "General"
    supplier_name: str = "Default Supplier"
    current_stock: int = Field(ge=0)
    reorder_level: int = Field(ge=0)
    safety_stock: int = 0
    supplier_lead_time_days: int = 7
    unit_price: float = Field(ge=0)
    units_sold: float = Field(default=0, ge=0)
    trend: float = 0
    monthly_sales: list[float] = Field(default_factory=list)
    forecast: list[float] = Field(default_factory=list)


class StockMovementInput(BaseModel):
    product_id: str
    movement_type: Literal["received", "sold", "adjustment"]
    quantity: int = Field(ge=0)
    note: str = ""


class SettingsInput(BaseModel):
    organization: str = Field(min_length=1, max_length=255)
    admin_email: str = Field(min_length=3, max_length=255)
    default_safety_stock_percent: float = Field(ge=0, le=500)
    default_supplier_lead_time_days: int = Field(ge=1, le=365)
    auto_generate_restock_orders: bool = False
    low_stock_email_alerts: bool = True


Base.metadata.create_all(bind=engine)
if inspect(engine).has_table("inventory_products"):
    inventory_columns = {column["name"] for column in inspect(engine).get_columns("inventory_products")}
    if "supplier_name" not in inventory_columns:
        with engine.begin() as connection:
            connection.execute(text("ALTER TABLE inventory_products ADD COLUMN supplier_name VARCHAR(255) NOT NULL DEFAULT 'Default Supplier'"))
if inspect(engine).has_table("restock_orders"):
    order_columns = {column["name"] for column in inspect(engine).get_columns("restock_orders")}
    if "dataset_mode" not in order_columns:
        with engine.begin() as connection:
            connection.execute(text("ALTER TABLE restock_orders ADD COLUMN dataset_mode VARCHAR(20) NOT NULL DEFAULT 'demo'"))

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
MAX_UPLOAD_MB = int(os.getenv("MAX_UPLOAD_MB", "500"))
MAX_UPLOAD_BYTES = MAX_UPLOAD_MB * 1024 * 1024


async def read_limited_upload(file: UploadFile) -> bytes:
    """Read an upload only when it is within the configured file-size limit."""
    if file.size is not None and file.size > MAX_UPLOAD_BYTES:
        raise HTTPException(
            status_code=413,
            detail=f"File exceeds the {MAX_UPLOAD_MB} MB upload limit.",
        )

    contents = await file.read(MAX_UPLOAD_BYTES + 1)
    if len(contents) > MAX_UPLOAD_BYTES:
        raise HTTPException(
            status_code=413,
            detail=f"File exceeds the {MAX_UPLOAD_MB} MB upload limit.",
        )
    return contents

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


@app.get("/api/settings")
def get_settings(db: Session = Depends(get_db)):
    row = db.query(AppSettings).filter_by(id=1).first()
    if row is None:
        return {
            "organization": "StockAI Retail Pvt Ltd",
            "admin_email": "admin@stockai.io",
            "default_safety_stock_percent": 40,
            "default_supplier_lead_time_days": 5,
            "auto_generate_restock_orders": False,
            "low_stock_email_alerts": True,
        }
    return {
        "organization": row.organization,
        "admin_email": row.admin_email,
        "default_safety_stock_percent": row.default_safety_stock_percent,
        "default_supplier_lead_time_days": row.default_supplier_lead_time_days,
        "auto_generate_restock_orders": row.auto_generate_restock_orders,
        "low_stock_email_alerts": row.low_stock_email_alerts,
        "updated_at": row.updated_at.isoformat(),
    }


@app.put("/api/settings")
def update_settings(settings: SettingsInput, db: Session = Depends(get_db)):
    row = db.query(AppSettings).filter_by(id=1).first()
    if row is None:
        row = AppSettings(id=1)
        db.add(row)
    row.organization = settings.organization.strip()
    row.admin_email = settings.admin_email.strip()
    row.default_safety_stock_percent = settings.default_safety_stock_percent
    row.default_supplier_lead_time_days = settings.default_supplier_lead_time_days
    row.auto_generate_restock_orders = settings.auto_generate_restock_orders
    row.low_stock_email_alerts = settings.low_stock_email_alerts
    db.commit()
    db.refresh(row)
    return get_settings(db)

# ==========================================
# CSV UPLOAD & POS INGESTION ENDPOINTS
# ==========================================

@app.post("/api/upload/preview")
@app.post("/upload/preview")
async def preview_upload(file: UploadFile = File(...)):
    """Parse CSV headers, suggest mappings, and return preview rows."""
    if not (file.filename or "").lower().endswith((".csv", ".txt")):
        raise HTTPException(status_code=400, detail="Only CSV files are supported.")
    
    contents = await read_limited_upload(file)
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
    date_format: Optional[str] = Form("auto"),
    db: Session = Depends(get_db),
):
    """
    Ingest user POS CSV, aggregate daily demand, auto-generate catalog,
    and retrain the forecasting models.
    """
    contents = await read_limited_upload(file)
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
            store_name=store_name or "My POS Store",
            date_format=date_format or "auto",
        )
        db.query(InventoryProduct).filter_by(dataset_mode="user").delete(synchronize_session=False)
        db.query(StockMovement).filter_by(dataset_mode="user").delete(synchronize_session=False)
        db.query(HiddenInventoryProduct).filter_by(dataset_mode="user").delete(synchronize_session=False)
        db.query(RestockOrder).filter_by(dataset_mode="user").delete(synchronize_session=False)
        db.commit()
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
        return []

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
        return []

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
        return []

    df = pd.read_csv(metrics_file)
    if "model_mae" in df.columns:
        def parse_model_scores(value):
            if pd.isna(value):
                return {}
            try:
                return json.loads(value)
            except (json.JSONDecodeError, TypeError):
                # Accept metrics written before model scores were JSON encoded.
                return ast.literal_eval(value)

        df["model_mae"] = df["model_mae"].apply(parse_model_scores)
    return df.to_dict(orient="records")

# ==========================================
# RESTOCK ENDPOINT
# ==========================================

@app.get("/restock")
def get_restock_recommendations(db: Session = Depends(get_db)):
    """Return smart restocking recommendations."""
    data_dir = get_active_data_dir()
    restock_file = data_dir / "restock_recommendations.csv"

    if not restock_file.exists():
        return []

    df = pd.read_csv(restock_file)
    mode = get_active_mode().get("mode", "demo")
    overrides = {row.product_id: row for row in db.query(InventoryProduct).filter_by(dataset_mode=mode).all()}
    hidden_ids = {row.product_id for row in db.query(HiddenInventoryProduct).filter_by(dataset_mode=mode).all()}
    if hidden_ids:
        df = df[~df["product_id"].astype(str).isin(hidden_ids)]
    for index, row in df.iterrows():
        override = overrides.get(str(row["product_id"]))
        if override is None:
            continue
        current_stock = override.current_stock
        safety_stock = override.safety_stock
        reorder_point = float(row.get("lead_time_demand", 0) or 0) + safety_stock
        df.at[index, "current_stock"] = current_stock
        df.at[index, "reorder_level"] = override.reorder_level
        df.at[index, "safety_stock"] = safety_stock
        df.at[index, "supplier_lead_time_days"] = override.supplier_lead_time_days
        df.at[index, "reorder_point"] = reorder_point
        df.at[index, "unit_price"] = override.unit_price
        df.at[index, "recommended_order"] = max(0, int(np.ceil(reorder_point - current_stock)))
        df.at[index, "status"] = "Critical" if current_stock <= safety_stock else "Restock" if current_stock <= reorder_point else "Healthy"
    records = df.replace({np.nan: None}).to_dict(orient="records")
    known_ids = {str(row["product_id"]) for row in records}
    for product_id, override in overrides.items():
        if product_id in known_ids:
            continue
        forecast = _json_array(override.forecast_json, [])
        monthly_demand = float(forecast[0]) if forecast else float(override.units_sold)
        daily_demand = monthly_demand / 30
        lead_demand = daily_demand * override.supplier_lead_time_days
        reorder_point = lead_demand + override.safety_stock
        recommended_order = max(0, int(np.ceil(reorder_point - override.current_stock)))
        status = "Critical" if override.current_stock <= override.safety_stock else "Restock" if override.current_stock <= reorder_point else "Healthy"
        records.append({
            "product_id": product_id,
            "product_name": override.product_name,
            "current_stock": override.current_stock,
            "reorder_level": override.reorder_level,
            "safety_stock": override.safety_stock,
            "supplier_lead_time_days": override.supplier_lead_time_days,
            "unit_price": override.unit_price,
            "lead_time_demand": round(lead_demand, 1),
            "lead_time_demand_q90": round(lead_demand + override.safety_stock, 1),
            "predicted_7_day_demand": round(daily_demand * 7, 1),
            "predicted_7_day_demand_q90": round(daily_demand * 7 + override.safety_stock, 1),
            "reorder_point": round(reorder_point, 1),
            "recommended_order": recommended_order,
            "status": status,
        })
    return records

# ==========================================
# PRODUCTS / INVENTORY ENDPOINT
# ==========================================

def _json_array(raw: str, fallback: list) -> list:
    try:
        value = json.loads(raw or "[]")
        return value if isinstance(value, list) else fallback
    except (json.JSONDecodeError, TypeError):
        return fallback


def _product_from_override(row: InventoryProduct) -> Dict[str, Any]:
    return {
        "product_id": row.product_id,
        "product_name": row.product_name,
        "category": row.category,
        "supplier_name": row.supplier_name,
        "current_stock": row.current_stock,
        "reorder_level": row.reorder_level,
        "safety_stock": row.safety_stock,
        "supplier_lead_time_days": row.supplier_lead_time_days,
        "unit_price": row.unit_price,
        "units_sold": row.units_sold,
        "trend": row.trend,
        "monthly_sales": _json_array(row.monthly_sales_json, []),
        "forecast": _json_array(row.forecast_json, []),
    }


def _base_products(data_dir: Path) -> list[Dict[str, Any]]:
    inventory_file = data_dir / "inventory.csv"
    if not inventory_file.exists():
        return []
    inventory = pd.read_csv(inventory_file).replace({np.nan: None})
    sales_file = data_dir / "sales.csv"
    sales = pd.read_csv(sales_file) if sales_file.exists() else pd.DataFrame()
    monthly_by_product: Dict[str, list[float]] = {}
    units_by_product: Dict[str, float] = {}
    trend_by_product: Dict[str, float] = {}
    if not sales.empty and {"date", "product_id", "quantity_sold"}.issubset(sales.columns):
        sales["date"] = pd.to_datetime(sales["date"], errors="coerce")
        sales["quantity_sold"] = pd.to_numeric(sales["quantity_sold"], errors="coerce").fillna(0)
        latest = sales["date"].max()
        if pd.notna(latest):
            recent = sales[sales["date"] > latest - pd.Timedelta(days=30)]
            prior = sales[(sales["date"] <= latest - pd.Timedelta(days=30)) & (sales["date"] > latest - pd.Timedelta(days=60))]
            current_totals = recent.groupby("product_id")["quantity_sold"].sum().to_dict()
            prior_totals = prior.groupby("product_id")["quantity_sold"].sum().to_dict()
            for pid, value in current_totals.items():
                units_by_product[str(pid)] = float(value)
            for pid, value in current_totals.items():
                previous = float(prior_totals.get(pid, 0))
                trend_by_product[str(pid)] = round(((float(value) - previous) / previous) * 100, 1) if previous else 0.0
            month_start = (latest.to_period("M") - 11).start_time
            window = sales[sales["date"] >= month_start].copy()
            window["month"] = window["date"].dt.to_period("M")
            monthly = window.groupby(["product_id", "month"])["quantity_sold"].sum()
            months = list(pd.period_range(month_start.to_period("M"), latest.to_period("M"), freq="M"))
            for pid in inventory["product_id"].astype(str):
                monthly_by_product[pid] = [float(monthly.get((pid, month), 0)) for month in months]

    timeline_file = data_dir / "forecast_timeline.csv"
    forecast_by_product: Dict[str, list[float]] = {}
    if timeline_file.exists():
        timeline = pd.read_csv(timeline_file)
        if {"product_id", "date", "predicted_demand", "is_future"}.issubset(timeline.columns):
            timeline["date"] = pd.to_datetime(timeline["date"], errors="coerce")
            future = timeline[timeline["is_future"].astype(str).str.lower().isin(["true", "1"])].copy()
            if not future.empty:
                future["month"] = future["date"].dt.to_period("M")
                grouped = future.groupby(["product_id", "month"])["predicted_demand"].sum()
                for pid in inventory["product_id"].astype(str):
                    product_months = grouped.loc[pid] if pid in grouped.index.get_level_values(0) else pd.Series(dtype=float)
                    forecast_by_product[pid] = [float(v) for v in product_months.sort_index().head(6).tolist()]

    records = []
    for raw in inventory.to_dict(orient="records"):
        pid = str(raw.get("product_id", ""))
        records.append({
            **raw,
            "product_id": pid,
            "product_name": raw.get("product_name") or pid,
            "category": raw.get("category") or "General",
            "supplier_name": raw.get("supplier_name") or "Default Supplier",
            "current_stock": int(raw.get("current_stock") or 0),
            "reorder_level": int(raw.get("reorder_level") or 0),
            "safety_stock": int(raw.get("safety_stock") or 0),
            "supplier_lead_time_days": int(raw.get("supplier_lead_time_days") or 7),
            "unit_price": float(raw.get("unit_price") or 0),
            "units_sold": units_by_product.get(pid, 0.0),
            "trend": trend_by_product.get(pid, 0.0),
            "monthly_sales": monthly_by_product.get(pid, [0.0] * 12),
            "forecast": forecast_by_product.get(pid, []),
        })
    return records


def _upsert_inventory_product(db: Session, mode: str, item: InventoryProductInput) -> InventoryProduct:
    hidden = db.query(HiddenInventoryProduct).filter_by(dataset_mode=mode, product_id=item.product_id).first()
    if hidden:
        db.delete(hidden)
    row = db.query(InventoryProduct).filter_by(dataset_mode=mode, product_id=item.product_id).first()
    if row is None:
        row = InventoryProduct(dataset_mode=mode, product_id=item.product_id)
        db.add(row)
    row.product_name = item.product_name
    row.category = item.category
    row.supplier_name = item.supplier_name
    row.current_stock = item.current_stock
    row.reorder_level = item.reorder_level
    row.safety_stock = item.safety_stock
    row.supplier_lead_time_days = item.supplier_lead_time_days
    row.unit_price = item.unit_price
    row.units_sold = item.units_sold
    row.trend = item.trend
    row.monthly_sales_json = json.dumps(item.monthly_sales)
    row.forecast_json = json.dumps(item.forecast)
    return row


@app.get("/products")
def get_products(db: Session = Depends(get_db)):
    """Return active-dataset inventory enriched with recent sales and forecast data."""
    mode = get_active_mode().get("mode", "demo")
    records = _base_products(get_active_data_dir())
    record_map = {item["product_id"]: item for item in records}
    for override in db.query(InventoryProduct).filter_by(dataset_mode=mode).all():
        record_map[override.product_id] = {**record_map.get(override.product_id, {}), **_product_from_override(override)}
    hidden_ids = {row.product_id for row in db.query(HiddenInventoryProduct).filter_by(dataset_mode=mode).all()}
    for product_id in hidden_ids:
        record_map.pop(product_id, None)
    return list(record_map.values())


@app.post("/products")
def save_product(item: InventoryProductInput, db: Session = Depends(get_db)):
    """Create or update an inventory product in the active dataset."""
    mode = get_active_mode().get("mode", "demo")
    _upsert_inventory_product(db, mode, item)
    db.commit()
    return _product_from_override(db.query(InventoryProduct).filter_by(dataset_mode=mode, product_id=item.product_id).first())


@app.post("/products/bulk")
def save_products(items: list[InventoryProductInput], db: Session = Depends(get_db)):
    """Create or update a batch of products in the active dataset."""
    mode = get_active_mode().get("mode", "demo")
    for item in items:
        _upsert_inventory_product(db, mode, item)
    db.commit()
    return {"status": "success", "saved": len(items)}


@app.delete("/products/{product_id}")
def delete_product(product_id: str, db: Session = Depends(get_db)):
    """Hide a product in this dataset, including products originating in CSV files."""
    mode = get_active_mode().get("mode", "demo")
    if not any(item["product_id"] == product_id for item in get_products(db)):
        raise HTTPException(status_code=404, detail="Product not found in the active dataset.")
    existing = db.query(HiddenInventoryProduct).filter_by(dataset_mode=mode, product_id=product_id).first()
    if existing is None:
        db.add(HiddenInventoryProduct(dataset_mode=mode, product_id=product_id))
    override = db.query(InventoryProduct).filter_by(dataset_mode=mode, product_id=product_id).first()
    if override:
        db.delete(override)
    db.commit()
    return {"status": "success", "product_id": product_id}


@app.get("/stock-movements")
def get_stock_movements(limit: int = 100, db: Session = Depends(get_db)):
    mode = get_active_mode().get("mode", "demo")
    rows = db.query(StockMovement).filter_by(dataset_mode=mode).order_by(StockMovement.created_at.desc()).limit(max(1, min(limit, 500))).all()
    return [{"id": row.id, "product_id": row.product_id, "product_name": row.product_name, "type": row.movement_type, "quantity": row.quantity, "before": row.before_stock, "after": row.after_stock, "note": row.note, "at": row.created_at.isoformat()} for row in rows]


@app.post("/stock-movements")
def create_stock_movement(movement: StockMovementInput, db: Session = Depends(get_db)):
    mode = get_active_mode().get("mode", "demo")
    product = next((item for item in get_products(db) if item["product_id"] == movement.product_id), None)
    if product is None:
        raise HTTPException(status_code=404, detail="Product not found in the active dataset.")
    before = int(product.get("current_stock", 0))
    if movement.movement_type == "received":
        after, logged_quantity = before + movement.quantity, movement.quantity
    elif movement.movement_type == "sold":
        after, logged_quantity = before - movement.quantity, movement.quantity
    else:
        after, logged_quantity = movement.quantity, movement.quantity - before
    if after < 0:
        raise HTTPException(status_code=400, detail="Sale quantity exceeds current stock.")
    monthly_sales = product.get("monthly_sales", [])
    forecast = product.get("forecast", [])
    units_sold = float(product.get("units_sold", 0))
    if movement.movement_type == "sold":
        units_sold += movement.quantity
        monthly_sales = list(monthly_sales) or [0.0] * 12
        monthly_sales[-1] = float(monthly_sales[-1]) + movement.quantity
    payload = InventoryProductInput(
        product_id=movement.product_id,
        product_name=product["product_name"],
        category=product.get("category") or "General",
        supplier_name=product.get("supplier_name") or "Default Supplier",
        current_stock=after,
        reorder_level=int(product.get("reorder_level", 0)),
        safety_stock=int(product.get("safety_stock", 0)),
        supplier_lead_time_days=int(product.get("supplier_lead_time_days", 7)),
        unit_price=float(product.get("unit_price", 0)),
        units_sold=units_sold,
        trend=float(product.get("trend", 0)),
        monthly_sales=monthly_sales,
        forecast=forecast,
    )
    _upsert_inventory_product(db, mode, payload)
    row = StockMovement(dataset_mode=mode, product_id=movement.product_id, product_name=product["product_name"], movement_type=movement.movement_type, quantity=logged_quantity, before_stock=before, after_stock=after, note=movement.note)
    db.add(row)
    db.commit()
    db.refresh(row)
    return {"id": row.id, "product_id": row.product_id, "product_name": row.product_name, "type": row.movement_type, "quantity": row.quantity, "before": row.before_stock, "after": row.after_stock, "note": row.note, "at": row.created_at.isoformat(), "product": _product_from_override(db.query(InventoryProduct).filter_by(dataset_mode=mode, product_id=movement.product_id).first())}

@app.post("/restock-orders")
def create_restock_order(
    order: RestockOrderCreate,
    db: Session = Depends(get_db),
):
    new_order = RestockOrder(
        product_id=order.product_id,
        product_name=order.product_name,
        quantity=order.quantity,
        dataset_mode=get_active_mode().get("mode", "demo"),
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
        .filter_by(dataset_mode=get_active_mode().get("mode", "demo"))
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
def get_sales(db: Session = Depends(get_db)):
    """Return real historical sales data for active dataset."""
    data_dir = get_active_data_dir()
    sales_file = data_dir / "sales.csv"
    inventory_file = data_dir / "inventory.csv"

    if sales_file.exists():
        sales = pd.read_csv(sales_file)
    else:
        sales = pd.DataFrame(columns=["date", "product_id", "product_name", "quantity_sold"])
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

    records = [
        {
            "id": f"csv-{index + 1}",
            "product": row["product_name"],
            "qty": int(row["quantity_sold"]),
            "value": f"₹{row['value']:,.0f}",
            "when": row["date"].strftime("%d %b %Y"),
        }
        for index, row in sales.head(1000).iterrows()
    ]
    mode = get_active_mode().get("mode", "demo")
    price_by_product = {}
    if inventory_file.exists():
        inventory_prices = pd.read_csv(inventory_file)
        if {"product_id", "unit_price"}.issubset(inventory_prices.columns):
            price_by_product.update(dict(zip(inventory_prices["product_id"].astype(str), inventory_prices["unit_price"].fillna(100.0))))
    for override in db.query(InventoryProduct).filter_by(dataset_mode=mode).all():
        price_by_product[override.product_id] = override.unit_price
    movement_rows = db.query(StockMovement).filter_by(dataset_mode=mode, movement_type="sold").order_by(StockMovement.created_at.desc()).all()
    recent_movements = []
    for movement in movement_rows:
        unit_price = price_by_product.get(movement.product_id, 100.0)
        recent_movements.append({
            "id": f"movement-{movement.id}",
            "product": movement.product_name,
            "qty": movement.quantity,
            "value": f"₹{movement.quantity * unit_price:,.0f}",
            "when": movement.created_at.strftime("%d %b %Y %H:%M"),
        })
    return recent_movements + records[:max(0, 1000 - len(recent_movements))]


if __name__ == "__main__":
    import uvicorn
    port = int(os.environ.get("PORT", 8000))
    uvicorn.run("app:app", host="0.0.0.0", port=port, reload=True)
