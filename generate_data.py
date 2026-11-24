import pandas as pd
import numpy as np
from pathlib import Path

BASE_DIR = Path(__file__).resolve().parent
DATA_DIR = BASE_DIR / "data"
DATA_DIR.mkdir(parents=True, exist_ok=True)

np.random.seed(42)

# ==========================================
# 1. CATALOG SPECIFICATION
# ==========================================

products = {
    "P001": {
        "name": "Student Ergonomic Backpack",
        "base_demand": 16,
        "school_factor": 3.4,     # High spike during school reopenings
        "holiday_factor": 1.2,
        "current_stock": 18,
        "reorder_level": 45,
        "safety_stock": 20,
        "lead_time": 5,
        "unit_price": 2499,
    },
    "P002": {
        "name": "Scientific Calculator FX-991",
        "base_demand": 12,
        "school_factor": 3.0,     # High spike during school reopenings
        "holiday_factor": 1.1,
        "current_stock": 28,
        "reorder_level": 50,
        "safety_stock": 15,
        "lead_time": 4,
        "unit_price": 1450,
    },
    "P003": {
        "name": "Premium Notebook Bundle (6-Pack)",
        "base_demand": 25,
        "school_factor": 3.8,     # Massive back-to-school spike
        "holiday_factor": 1.3,
        "current_stock": 75,
        "reorder_level": 110,
        "safety_stock": 35,
        "lead_time": 3,
        "unit_price": 599,
    },
    "P004": {
        "name": "Student Laptop 14-inch",
        "base_demand": 8,
        "school_factor": 2.2,     # School reopening + festive tech sales
        "holiday_factor": 2.5,
        "current_stock": 8,
        "reorder_level": 22,
        "safety_stock": 10,
        "lead_time": 7,
        "unit_price": 48999,
    },
    "P005": {
        "name": "Festive Gift Hamper Deluxe",
        "base_demand": 6,
        "school_factor": 0.8,
        "holiday_factor": 4.8,    # Huge spike in Oct, Nov, Dec (Diwali/Christmas/New Year)
        "current_stock": 14,
        "reorder_level": 35,
        "safety_stock": 15,
        "lead_time": 6,
        "unit_price": 3200,
    },
    "P006": {
        "name": "Wireless Noise-Canceling Headphones",
        "base_demand": 14,
        "school_factor": 1.4,
        "holiday_factor": 3.0,    # Cyber week & holiday gifting
        "current_stock": 32,
        "reorder_level": 40,
        "safety_stock": 15,
        "lead_time": 4,
        "unit_price": 6999,
    },
    "P007": {
        "name": "Smart Fitness Watch",
        "base_demand": 12,
        "school_factor": 1.1,
        "holiday_factor": 2.6,    # Year-end gifting & Jan New Year resolutions
        "current_stock": 55,
        "reorder_level": 30,
        "safety_stock": 10,
        "lead_time": 5,
        "unit_price": 4500,
    },
    "P008": {
        "name": "Desk Study Lamp (LED)",
        "base_demand": 10,
        "school_factor": 2.2,     # Back-to-school & exam season
        "holiday_factor": 1.3,
        "current_stock": 60,
        "reorder_level": 25,
        "safety_stock": 10,
        "lead_time": 3,
        "unit_price": 1299,
    },
}

# ==========================================
# 2. GENERATE HISTORICAL DAILY SALES
# ==========================================

start_date = "2025-01-01"
end_date = "2026-08-31"
dates = pd.date_range(start=start_date, end=end_date, freq="D")

sales_rows = []

for product_id, info in products.items():
    name = info["name"]
    base = info["base_demand"]
    school_multiplier = info["school_factor"]
    holiday_multiplier = info["holiday_factor"]

    for date in dates:
        month = date.month
        day = date.day
        day_of_week = date.dayofweek

        # Weekend shopping boost (Fri-Sat-Sun)
        weekend_boost = 1.25 if day_of_week in [4, 5, 6] else 1.0

        # School Reopening surge:
        # Primary: May (2.0x), June (3.2x), July (2.5x)
        # Secondary: January (1.8x)
        if month in [5, 6, 7]:
            intensity = 0.6 if month == 5 else (1.0 if month == 6 else 0.8)
            school_effect = 1.0 + (school_multiplier - 1.0) * intensity
        elif month == 1 and day <= 25:
            school_effect = 1.0 + (school_multiplier - 1.0) * 0.45
        else:
            school_effect = 1.0

        # Holiday & Festival surge:
        # October (Diwali/Navratri/Halloween: 0.7 intensity)
        # November (Black Friday / Cyber Week: 0.85 intensity)
        # December (Christmas / Year-end: 1.0 intensity)
        if month == 10:
            holiday_effect = 1.0 + (holiday_multiplier - 1.0) * 0.70
        elif month == 11:
            holiday_effect = 1.0 + (holiday_multiplier - 1.0) * 0.85
        elif month == 12:
            holiday_effect = 1.0 + (holiday_multiplier - 1.0) * 1.00
        elif month == 1 and day <= 7:
            holiday_effect = 1.0 + (holiday_multiplier - 1.0) * 0.35  # New Year tail
        else:
            holiday_effect = 1.0

        # Smooth baseline annual cycle + random Gaussian noise
        annual_cycle = 1.0 + 0.08 * np.sin(2 * np.pi * date.dayofyear / 365)
        noise = np.random.normal(0, 1.8)

        daily_demand = base * weekend_boost * school_effect * holiday_effect * annual_cycle + noise
        quantity = max(0, int(round(daily_demand)))

        sales_rows.append({
            "date": date.strftime("%Y-%m-%d"),
            "product_id": product_id,
            "product_name": name,
            "quantity_sold": quantity,
        })

sales_df = pd.DataFrame(sales_rows)
sales_df.to_csv(DATA_DIR / "sales.csv", index=False)
print(f"Generated {len(sales_df)} sales records saved to {DATA_DIR / 'sales.csv'}")

# ==========================================
# 3. GENERATE CURRENT INVENTORY DATASET
# ==========================================

inventory_rows = []
for product_id, info in products.items():
    inventory_rows.append({
        "product_id": product_id,
        "product_name": info["name"],
        "current_stock": info["current_stock"],
        "reorder_level": info["reorder_level"],
        "safety_stock": info["safety_stock"],
        "supplier_lead_time_days": info["lead_time"],
        "unit_price": info["unit_price"],
    })

inventory_df = pd.DataFrame(inventory_rows)
inventory_df.to_csv(DATA_DIR / "inventory.csv", index=False)
print(f"Generated inventory records for {len(inventory_df)} products saved to {DATA_DIR / 'inventory.csv'}")
