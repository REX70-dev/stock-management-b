import json
import shutil
from pathlib import Path
from typing import Dict, Any

BASE_DIR = Path(__file__).resolve().parent
DATA_DIR = BASE_DIR / "data"
DEMO_DIR = DATA_DIR / "demo"
USER_DIR = DATA_DIR / "user"
CONFIG_FILE = DATA_DIR / "active_mode.json"

def get_active_mode() -> Dict[str, Any]:
    """Return the currently active dataset mode and metadata."""
    if CONFIG_FILE.exists():
        try:
            with open(CONFIG_FILE, "r") as f:
                data = json.load(f)
                return data
        except Exception:
            pass
    return {
        "mode": "demo",
        "store_name": "Demo Store (Seasonal Retail)",
        "num_products": 8,
        "date_range": "2025-01-01 to 2026-08-31",
        "is_demo": True
    }

def get_active_data_dir() -> Path:
    """Return the Path to the directory for the currently active dataset."""
    mode_info = get_active_mode()
    if mode_info.get("mode") == "user":
        # Check if user data exists
        if (USER_DIR / "sales.csv").exists() and (USER_DIR / "forecast_timeline.csv").exists():
            return USER_DIR
    
    # Fallback to demo dir if demo exists, else root DATA_DIR
    if (DEMO_DIR / "sales.csv").exists():
        return DEMO_DIR
    return DATA_DIR

def set_active_mode(mode: str, metadata: Dict[str, Any] = None) -> Dict[str, Any]:
    """Switch active mode between 'demo' and 'user'."""
    if mode not in ["demo", "user"]:
        raise ValueError("Mode must be 'demo' or 'user'")
    
    if metadata is None:
        metadata = {}

    if mode == "demo":
        config = {
            "mode": "demo",
            "store_name": "Demo Store (Seasonal Retail)",
            "num_products": 8,
            "date_range": "2025-01-01 to 2026-08-31",
            "is_demo": True
        }
        # Copy demo files back to root DATA_DIR for compatibility
        if DEMO_DIR.exists():
            for f in DEMO_DIR.glob("*.csv"):
                shutil.copy2(f, DATA_DIR / f.name)
    else:
        config = {
            "mode": "user",
            "store_name": metadata.get("store_name", "My Uploaded Store"),
            "num_products": metadata.get("num_products", 0),
            "date_range": metadata.get("date_range", "N/A"),
            "is_demo": False,
            "updated_at": metadata.get("updated_at")
        }
        # Copy user files to root DATA_DIR for compatibility
        if USER_DIR.exists():
            for f in USER_DIR.glob("*.csv"):
                shutil.copy2(f, DATA_DIR / f.name)

    CONFIG_FILE.parent.mkdir(parents=True, exist_ok=True)
    with open(CONFIG_FILE, "w") as f:
        json.dump(config, f, indent=2)

    return config
