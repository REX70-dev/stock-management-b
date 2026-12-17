try:
    from database import Base, engine
    from models import AppSettings, HiddenInventoryProduct, InventoryProduct, RestockOrder, StockMovement
except ImportError:
    from bkend.database import Base, engine
    from bkend.models import AppSettings, HiddenInventoryProduct, InventoryProduct, RestockOrder, StockMovement

Base.metadata.create_all(bind=engine)

print("Database tables created successfully")
