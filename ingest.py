import csv
import csv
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
    """Read comma, semicolon, tab, or pipe-delimited POS exports safely."""
    if not file_bytes:
        raise ValueError("The uploaded CSV is empty.")

    encodings = ["utf-8-sig", "utf-16", "cp1252", "latin1"]
    last_error = None
    for encoding in encodings:
        try:
            sample = file_bytes[:65536].decode(encoding)
            try:
                delimiter = csv.Sniffer().sniff(sample, delimiters=",;\t|").delimiter
            except csv.Error:
                delimiter = max(",;\t|", key=lambda char: sample.splitlines()[0].count(char))
            frame = pd.read_csv(
                io.BytesIO(file_bytes),
                encoding=encoding,
                sep=delimiter,
                engine="python",
                on_bad_lines="error",
            )
            frame.columns = [str(column).replace("\ufeff", "").strip() for column in frame.columns]
            if frame.empty or len(frame.columns) < 2:
                raise ValueError("Could not identify a header and data columns. Check the delimiter and header row.")
            if len(set(frame.columns)) != len(frame.columns):
                raise ValueError("The CSV contains duplicate column names. Rename the duplicate headers and try again.")
            return frame.dropna(how="all")
        except Exception as exc:
            last_error = exc
    raise ValueError(f"Could not parse the CSV: {last_error}")


def _header_key(column: str) -> str:
    text = re.sub(r"([a-z0-9])([A-Z])", r"\1 \2", str(column).strip())
    return re.sub(r"[^a-z0-9]+", " ", text.lower()).strip()


def _date_format_info(values: pd.Series) -> Dict[str, Any]:
    """Infer unambiguous numeric date ordering; flag DMY/MDY ambiguity."""
    non_empty = values.dropna().astype(str).str.strip()
    non_empty = non_empty[non_empty.ne("")]
    if len(non_empty) > 1000:
        sample_indexes = np.linspace(0, len(non_empty) - 1, num=1000, dtype=int)
        examples = non_empty.iloc[sample_indexes].tolist()
    else:
        examples = non_empty.tolist()
    if not examples:
        return {"guess": "auto", "ambiguous": False}
    if all(re.match(r"^\d{4}[-/.]\d{1,2}[-/.]\d{1,2}", value) for value in examples):
        return {"guess": "iso", "ambiguous": False}

    day_first = False
    month_first = False
    saw_numeric_date = False
    for value in examples:
        match = re.match(r"^(\d{1,2})[-/.](\d{1,2})[-/.](\d{2,4})(?:\D|$)", value)
        if not match:
            continue
        first, second = int(match.group(1)), int(match.group(2))
        saw_numeric_date = True
        day_first |= first > 12 and second <= 12
        month_first |= second > 12 and first <= 12
    if day_first and month_first:
        return {"guess": "auto", "ambiguous": True}
    if day_first:
        return {"guess": "dayfirst", "ambiguous": False}
    if month_first:
        return {"guess": "monthfirst", "ambiguous": False}
    return {"guess": "auto", "ambiguous": saw_numeric_date}


def _parse_dates(values: pd.Series, date_format: str = "auto") -> pd.Series:
    """Parse mixed date strings once per unique value to handle large exports."""
    options = _date_format_info(values)
    if options["ambiguous"] and date_format not in {"dayfirst", "monthfirst"}:
        raise ValueError(
            "The dates are ambiguous (for example 03/04/2025). Choose Day-first or Month-first in the upload form, or convert the dates to YYYY-MM-DD."
        )
    dayfirst = date_format == "dayfirst" or (date_format == "auto" and options["guess"] == "dayfirst")
    text = values.astype("string").str.strip()
    unique = text.dropna().unique()
    parsed = {}
    for value in unique:
        try:
            if re.fullmatch(r"\d{8}", str(value)):
                parsed[value] = pd.to_datetime(str(value), format="%Y%m%d", errors="coerce")
            elif re.fullmatch(r"\d+(?:\.0+)?", str(value)) and 20000 <= float(value) <= 80000:
                parsed[value] = pd.Timestamp("1899-12-30") + pd.to_timedelta(float(value), unit="D")
            else:
                parsed[value] = pd.to_datetime(value, errors="coerce", dayfirst=dayfirst)
        except (TypeError, ValueError, OverflowError):
            parsed[value] = pd.NaT
    return text.map(parsed)


def _parse_numeric(values: pd.Series) -> pd.Series:
    """Parse currency and common US/European thousands/decimal separators."""
    def one(value):
        if pd.isna(value):
            return np.nan
        if isinstance(value, (int, float, np.number)):
            return float(value)
        text = str(value).strip()
        if not text:
            return np.nan
        negative = text.startswith("(") and text.endswith(")")
        text = re.sub(r"[^0-9,\.\-+]", "", text)
        if not text or text in {"-", "+", ".", ","}:
            return np.nan
        if "," in text and "." in text:
            if text.rfind(",") > text.rfind("."):
                text = text.replace(".", "").replace(",", ".")
            else:
                text = text.replace(",", "")
        elif "," in text:
            tail = len(text) - text.rfind(",") - 1
            text = text.replace(",", ".") if tail in (1, 2) else text.replace(",", "")
        elif text.count(".") > 1:
            parts = text.split(".")
            text = "".join(parts[:-1]) + "." + parts[-1]
        try:
            number = float(text)
            return -abs(number) if negative else number
        except ValueError:
            return np.nan

    return values.map(one).astype(float)


def detect_columns(columns: List[str]) -> Dict[str, Optional[str]]:
    """Smart heuristic column detection for arbitrary POS CSV headers."""
    col_map = {
        "date_col": None,
        "product_col": None,
        "quantity_col": None,
        "price_col": None,
        "category_col": None,
    }

    normalized = {column: _header_key(column) for column in columns}

    def pick(predicate):
        return next((column for column in columns if predicate(normalized[column])), None)

    col_map["date_col"] = pick(lambda h: h in {"date", "day", "order date", "transaction date", "sales date", "invoice date", "created at", "date created", "timestamp", "transaction time"}
                                or ("date" in h and any(word in h for word in ("order", "transaction", "created", "sale")))
                                or "timestamp" in h)
    col_map["product_col"] = pick(lambda h: h in {"product name", "item name", "product title", "item title", "product description", "description", "product", "item", "sku", "product id", "item id", "title"}
                                   or h.endswith(" product name") or h.endswith(" item name") or h.endswith(" sku"))
    col_map["quantity_col"] = pick(lambda h: h in {"quantity sold", "units sold", "qty sold", "quantity", "qty", "units", "sold", "items sold", "count", "number sold"}
                                    or "quantity" in h or "qty" in h or "units sold" in h)
    col_map["price_col"] = pick(lambda h: h in {"unit price", "price per unit", "price per item", "unit cost", "price", "total", "amount", "revenue", "sales amount", "net sales", "line total", "line amount"}
                                 or "price per unit" in h or "price per item" in h or "unit price" in h or "line total" in h or "line amount" in h or "revenue" in h)
    col_map["category_col"] = pick(lambda h: h in {"category", "department", "dept", "type", "group"})

    return col_map


def preview_csv_data(file_bytes: bytes) -> Dict[str, Any]:
    """Parse top rows and suggest mappings for the frontend column mapper modal."""
    df = _read_csv_with_fallback(file_bytes)
    columns = [str(c).strip() for c in df.columns]
    df.columns = columns

    detected = detect_columns(columns)
    date_info = _date_format_info(df[detected["date_col"]]) if detected["date_col"] else {"guess": "auto", "ambiguous": False}
    preview_df = df.head(5).replace({np.nan: None})

    return {
        "status": "success",
        "total_rows_estimate": len(df),
        "columns": columns,
        "detected_mapping": detected,
        "preview_rows": preview_df.to_dict(orient="records"),
        "date_format_guess": date_info["guess"],
        "date_format_ambiguous": date_info["ambiguous"],
    }


def process_pos_csv(
    file_bytes: bytes,
    mapping: Dict[str, str],
    store_name: str = "My Uploaded Store",
    date_format: str = "auto",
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

    # 1. Parse dates and retain quality counts instead of silently accepting bad rows.
    raw_df["_clean_date"] = _parse_dates(raw_df[date_col], date_format=date_format)
    valid_df = raw_df.dropna(subset=["_clean_date"]).copy()
    invalid_date_rows = len(raw_df) - len(valid_df)
    if len(valid_df) == 0:
        raise ValueError("Could not parse any valid dates from the selected Date column.")

    # Format date strictly to YYYY-MM-DD
    valid_df["_clean_date"] = valid_df["_clean_date"].dt.normalize()

    # 2. Clean Product Names
    valid_df["_clean_prod"] = valid_df[prod_col].astype("string").str.strip()
    invalid_product_rows = valid_df["_clean_prod"].isna() | valid_df["_clean_prod"].str.lower().isin(["", "nan", "none", "null"])
    invalid_product_count = int(invalid_product_rows.sum())
    valid_df = valid_df.loc[~invalid_product_rows].copy()
    if valid_df.empty:
        raise ValueError("No rows have both a valid date and a product value.")

    # 3. Parse quantity strings; malformed values are excluded and counted, not changed to zero.
    valid_df["_clean_qty"] = _parse_numeric(valid_df[qty_col])
    invalid_quantity_rows = valid_df["_clean_qty"].isna()
    invalid_quantity_count = int(invalid_quantity_rows.sum())
    valid_df = valid_df.loc[~invalid_quantity_rows].copy()
    if valid_df.empty:
        raise ValueError("No valid numeric quantities were found in the selected Quantity column.")

    # Assign stable Product IDs after invalid quantity rows are removed.
    unique_prods = sorted(valid_df["_clean_prod"].astype(str).unique())
    prod_id_map = {name: f"P{i+1:03d}" for i, name in enumerate(unique_prods)}
    valid_df["product_id"] = valid_df["_clean_prod"].map(prod_id_map)
    valid_df["product_name"] = valid_df["_clean_prod"].astype(str)

    # 4. Parse prices; line totals are converted to per-unit prices for the catalog.
    if price_col and price_col in valid_df.columns:
        parsed_price = _parse_numeric(valid_df[price_col])
        price_header = _header_key(price_col)
        is_line_total = price_header in {"total", "amount", "line total", "sales amount", "revenue"} or any(
            term in price_header for term in ("total", "amount", "revenue")
        ) and "unit" not in price_header
        if is_line_total:
            valid_df["_clean_price"] = parsed_price / valid_df["_clean_qty"].replace(0, np.nan)
        else:
            valid_df["_clean_price"] = parsed_price
    else:
        valid_df["_clean_price"] = np.nan
    valid_df["_price_weight"] = np.where(
        valid_df["_clean_price"].notna() & (valid_df["_clean_qty"] > 0),
        valid_df["_clean_qty"], 0.0
    )
    valid_df["_price_value"] = valid_df["_clean_price"].fillna(0.0) * valid_df["_price_weight"]

    # 5. Aggregate multiple transactions on the same day for the same product
    agg_df = (
        valid_df
        .groupby(["_clean_date", "product_id", "product_name"], as_index=False)
        .agg(
            quantity_sold=("_clean_qty", "sum"),
            _price_value=("_price_value", "sum"),
            _price_weight=("_price_weight", "sum"),
        )
        .rename(columns={"_clean_date": "date"})
    )
    agg_df["unit_price"] = agg_df["_price_value"].div(agg_df["_price_weight"].replace(0, np.nan))
    agg_df = agg_df.drop(columns=["_price_value", "_price_weight"])
    # Returns offset same-day sales; demand cannot be negative.
    agg_df["quantity_sold"] = agg_df["quantity_sold"].clip(lower=0)
    net_zero_rows = int((agg_df["quantity_sold"] <= 0).sum())
    agg_df = agg_df[agg_df["quantity_sold"] > 0].copy()
    if agg_df.empty:
        raise ValueError("No positive net sales remain after combining sales and returns.")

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
        sub_reindexed["quantity_sold"] = sub_reindexed["quantity_sold"].fillna(0).clip(lower=0).astype(float)
        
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
        "import_quality": {
            "input_rows": int(len(raw_df)),
            "invalid_date_rows": int(invalid_date_rows),
            "invalid_product_rows": invalid_product_count,
            "invalid_quantity_rows": invalid_quantity_count,
            "net_zero_or_return_only_days_removed": net_zero_rows,
        },
        "forecast_summary": forecast_summary,
        "restock_summary": restock_summary
    }
