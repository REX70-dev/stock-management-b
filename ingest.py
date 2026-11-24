import io
import re
import datetime
from pathlib import Path
from typing import Dict, Any, Optional, List
import pandas as pd
import numpy as np

BASE_DIR = Path(__file__).resolve().parent
DATA_DIR = BASE_DIR / "data"
USER_DIR = DATA_DIR / "user"

try:
    from dataset_manager import set_active_mode
    from forecast import run_forecast_pipeline
    from restock import run_restock_pipeline
except ImportError:
    from bkend.dataset_manager import set_active_mode
    from bkend.forecast import run_forecast_pipeline
    from bkend.restock import run_restock_pipeline


def _read_csv_with_fallback(file_bytes: bytes) -> pd.DataFrame:
    """Read CSV attempting standard UTF-8 first, then common POS export encodings."""
    encodings = ["utf-8", "utf-8-sig", "latin1", "cp1252", "iso-8859-1"]
    for enc in encodings:
        try:
            return pd.read_csv(io.BytesIO(file_bytes), encoding=enc)
        except (UnicodeDecodeError, Exception):
            continue
    # Fallback with replace
    return pd.read_csv(io.BytesIO(file_bytes), encoding="latin1", on_bad_lines="skip")


def detect_columns(columns: List[str]) -> Dict[str, Optional[str]]:
    """Smart heuristic column detection for arbitrary POS CSV headers."""
    col_map = {
        "date_col": None,
        "product_col": None,
        "quantity_col": None,
        "price_col": None,
        "category_col": None,
    }

    # Regex patterns
    date_patterns = [r"^date$", r"transaction.*date", r"order.*date", r"timestamp", r"created.*at", r"day", r"time"]
    prod_patterns = [r"^product.*name$", r"^item.*name$", r"^product$", r"^item$", r"^sku$", r"^title$", r"^description$", r"^product.*id$"]
    qty_patterns = [r"^quantity.*sold$", r"^units.*sold$", r"^qty$", r"^quantity$", r"^units$", r"^count$", r"^volume$", r"^sold$"]
    price_patterns = [r"^unit.*price$", r"^price$", r"^amount$", r"^sales$", r"^total$", r"^rate$", r"^cost$"]
    cat_patterns = [r"^category$", r"^department$", r"^dept$", r"^type$", r"^group$"]

    cols_lower = [str(c).strip().lower() for c in columns]

    def find_match(patterns):
        for pattern in patterns:
            for i, col in enumerate(cols_lower):
                if re.search(pattern, col):
                    return columns[i]
        return None

    col_map["date_col"] = find_match(date_patterns)
    col_map["product_col"] = find_match(prod_patterns)
    col_map["quantity_col"] = find_match(qty_patterns)
    col_map["price_col"] = find_match(price_patterns)
    col_map["category_col"] = find_match(cat_patterns)

    # Fallbacks if strict pattern didn't catch
    if not col_map["date_col"]:
        for i, col in enumerate(cols_lower):
            if "date" in col:
                col_map["date_col"] = columns[i]
                break

    if not col_map["product_col"]:
        for i, col in enumerate(cols_lower):
            if any(k in col for k in ["item", "product", "sku", "name"]):
                col_map["product_col"] = columns[i]
                break

    if not col_map["quantity_col"]:
        for i, col in enumerate(cols_lower):
            if any(k in col for k in ["qty", "quant", "sold", "unit", "count"]):
                col_map["quantity_col"] = columns[i]
                break

    return col_map


def preview_csv_data(file_bytes: bytes) -> Dict[str, Any]:
    """Parse top rows and suggest mappings for the frontend column mapper modal."""
    df = _read_csv_with_fallback(file_bytes)
    columns = [str(c).strip() for c in df.columns]
    df.columns = columns

    detected = detect_columns(columns)
    preview_df = df.head(5).replace({np.nan: None})

    return {
        "status": "success",
        "total_rows_estimate": len(df),
        "columns": columns,
        "detected_mapping": detected,
        "preview_rows": preview_df.to_dict(orient="records")
    }


def process_pos_csv(
    file_bytes: bytes,
    mapping: Dict[str, str],
    store_name: str = "My Uploaded Store"
) -> Dict[str, Any]:
    """
    Ingest arbitrary POS CSV:
    1. Clean dates and numbers
    2. Aggregate receipt-level rows by (date, product)
    3. Fill missing zero-sales days across continuous date range
    4. Auto-generate inventory catalog if missing
    5. Retrain Random Forest forecast & recompute restocking parameters
    """
    raw_df = _read_csv_with_fallback(file_bytes)
    raw_df.columns = [str(c).strip() for c in raw_df.columns]

    date_col = mapping.get("date_col")
    prod_col = mapping.get("product_col")
    qty_col = mapping.get("quantity_col")
    price_col = mapping.get("price_col")
    cat_col = mapping.get("category_col")

    if not date_col or date_col not in raw_df.columns:
        raise ValueError(f"Date column '{date_col}' not found in uploaded CSV.")
    if not prod_col or prod_col not in raw_df.columns:
        raise ValueError(f"Product column '{prod_col}' not found in uploaded CSV.")
    if not qty_col or qty_col not in raw_df.columns:
        raise ValueError(f"Quantity column '{qty_col}' not found in uploaded CSV.")

    # 1. Parse Dates
    raw_df["_clean_date"] = pd.to_datetime(raw_df[date_col], errors="coerce")
    valid_df = raw_df.dropna(subset=["_clean_date"]).copy()
    if len(valid_df) == 0:
        raise ValueError("Could not parse any valid dates from the selected Date column.")

    # Format date strictly to YYYY-MM-DD
    valid_df["_clean_date"] = valid_df["_clean_date"].dt.normalize()

    # 2. Clean Product Names
    valid_df["_clean_prod"] = valid_df[prod_col].astype(str).str.strip()
    valid_df = valid_df[valid_df["_clean_prod"].str.len() > 0]

    # Assign stable Product IDs (P001, P002, etc.)
    unique_prods = sorted(valid_df["_clean_prod"].unique())
    prod_id_map = {name: f"P{i+1:03d}" for i, name in enumerate(unique_prods)}
    valid_df["product_id"] = valid_df["_clean_prod"].map(prod_id_map)
    valid_df["product_name"] = valid_df["_clean_prod"]

    # 3. Clean Quantity
    valid_df["_clean_qty"] = pd.to_numeric(valid_df[qty_col], errors="coerce").fillna(0).clip(lower=0)

    # 4. Clean Price if available
    if price_col and price_col in valid_df.columns:
        valid_df["_clean_price"] = pd.to_numeric(valid_df[price_col], errors="coerce").fillna(0)
    else:
        valid_df["_clean_price"] = 0.0

    # 5. Aggregate multiple transactions on the same day for the same product
    agg_df = (
        valid_df
        .groupby(["_clean_date", "product_id", "product_name"], as_index=False)
        .agg(
            quantity_sold=("_clean_qty", "sum"),
            unit_price=("_clean_price", "mean")
        )
        .rename(columns={"_clean_date": "date"})
    )

    # 6. Continuous Calendar Resampling (Crucial: Fill zero-sales days)
    min_date = agg_df["date"].min()
    max_date = agg_df["date"].max()
    full_date_idx = pd.date_range(min_date, max_date, freq="D")

    reindexed_rows = []
    for prod_id, prod_name in agg_df[["product_id", "product_name"]].drop_duplicates().values:
        sub = agg_df[agg_df["product_id"] == prod_id].set_index("date")
        sub_reindexed = sub.reindex(full_date_idx)
        sub_reindexed["product_id"] = prod_id
        sub_reindexed["product_name"] = prod_name
        sub_reindexed["quantity_sold"] = sub_reindexed["quantity_sold"].fillna(0).astype(int)
        
        # Fill price if available, else standard fallback
        avg_price = sub["unit_price"].replace(0, np.nan).mean()
        if pd.isna(avg_price) or avg_price <= 0:
            avg_price = 199.0
        sub_reindexed["unit_price"] = sub_reindexed["unit_price"].fillna(avg_price)

        sub_reindexed = sub_reindexed.reset_index().rename(columns={"index": "date"})
        sub_reindexed["date"] = sub_reindexed["date"].dt.strftime("%Y-%m-%d")
        reindexed_rows.append(sub_reindexed)

    daily_sales_df = pd.concat(reindexed_rows, ignore_index=True)
    daily_sales_df = daily_sales_df.sort_values(["product_id", "date"])

    # 7. Auto-Generate Inventory Catalog
    inventory_records = []
    for prod_id in unique_prods:
        p_id = prod_id_map[prod_id]
        p_sales = daily_sales_df[daily_sales_df["product_id"] == p_id]
        
        total_units = p_sales["quantity_sold"].sum()
        days_span = max(1, len(p_sales))
        avg_daily = max(1.0, float(total_units) / float(days_span))
        
        u_price = float(p_sales["unit_price"].mean())
        if u_price <= 0:
            u_price = 149.0
        u_cost = round(u_price * 0.65, 2)

        lead_time = 7
        safety_stock = max(5, int(round(avg_daily * 3)))
        current_stock = max(safety_stock + 2, int(round(avg_daily * 10)))

        inventory_records.append({
            "product_id": p_id,
            "product_name": prod_id,
            "category": "Retail",
            "current_stock": current_stock,
            "safety_stock": safety_stock,
            "supplier_lead_time_days": lead_time,
            "unit_price": round(u_price, 2),
            "unit_cost": u_cost
        })

    inventory_df = pd.DataFrame(inventory_records)

    # 8. Save user dataset files
    USER_DIR.mkdir(parents=True, exist_ok=True)
    sales_path = USER_DIR / "sales.csv"
    inv_path = USER_DIR / "inventory.csv"

    daily_sales_df.to_csv(sales_path, index=False)
    inventory_df.to_csv(inv_path, index=False)

    # 9. Retrain ML Forecast & Restocking recommendations
    forecast_summary = run_forecast_pipeline(data_dir=USER_DIR, forecast_days=30)
    restock_summary = run_restock_pipeline(data_dir=USER_DIR)

    # 10. Activate 'user' mode
    date_str = f"{min_date.strftime('%Y-%m-%d')} to {max_date.strftime('%Y-%m-%d')}"
    active_meta = {
        "store_name": store_name,
        "num_products": len(unique_prods),
        "date_range": date_str,
        "updated_at": datetime.datetime.now().strftime("%Y-%m-%d %H:%M:%S")
    }
    set_active_mode("user", active_meta)

    return {
        "status": "success",
        "message": f"Successfully ingested {len(unique_prods)} products across {len(full_date_idx)} days.",
        "store_name": store_name,
        "num_products": len(unique_prods),
        "date_range": date_str,
        "total_sales_rows": len(daily_sales_df),
        "forecast_summary": forecast_summary,
        "restock_summary": restock_summary
    }
