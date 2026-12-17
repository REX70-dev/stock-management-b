from datetime import datetime

from sqlalchemy import Boolean, DateTime, Float, Integer, String, Text, UniqueConstraint
from sqlalchemy.orm import Mapped, mapped_column

try:
    from database import Base
except ImportError:
    from bkend.database import Base

class RestockOrder(Base):
    __tablename__ = "restock_orders"

    id: Mapped[int] = mapped_column(
        Integer,
        primary_key=True,
        index=True,
    )

    product_id: Mapped[str] = mapped_column(
        String(50),
        nullable=False,
    )

    product_name: Mapped[str] = mapped_column(
        String(255),
        nullable=False,
    )

    dataset_mode: Mapped[str] = mapped_column(String(20), nullable=False, default="demo", index=True)

    quantity: Mapped[int] = mapped_column(
        Integer,
        nullable=False,
    )

    status: Mapped[str] = mapped_column(
        String(20),
        nullable=False,
        default="pending",
    )

    created_at: Mapped[datetime] = mapped_column(
        DateTime,
        default=datetime.utcnow,
        nullable=False,
    )


class InventoryProduct(Base):
    __tablename__ = "inventory_products"
    __table_args__ = (UniqueConstraint("dataset_mode", "product_id", name="uq_inventory_mode_product"),)

    id: Mapped[int] = mapped_column(Integer, primary_key=True, index=True)
    dataset_mode: Mapped[str] = mapped_column(String(20), nullable=False, index=True)
    product_id: Mapped[str] = mapped_column(String(100), nullable=False)
    product_name: Mapped[str] = mapped_column(String(255), nullable=False)
    category: Mapped[str] = mapped_column(String(100), nullable=False, default="General")
    supplier_name: Mapped[str] = mapped_column(String(255), nullable=False, default="Default Supplier")
    current_stock: Mapped[int] = mapped_column(Integer, nullable=False, default=0)
    reorder_level: Mapped[int] = mapped_column(Integer, nullable=False, default=0)
    safety_stock: Mapped[int] = mapped_column(Integer, nullable=False, default=0)
    supplier_lead_time_days: Mapped[int] = mapped_column(Integer, nullable=False, default=7)
    unit_price: Mapped[float] = mapped_column(Float, nullable=False, default=0)
    units_sold: Mapped[float] = mapped_column(Float, nullable=False, default=0)
    trend: Mapped[float] = mapped_column(Float, nullable=False, default=0)
    monthly_sales_json: Mapped[str] = mapped_column(Text, nullable=False, default="[]")
    forecast_json: Mapped[str] = mapped_column(Text, nullable=False, default="[]")


class StockMovement(Base):
    __tablename__ = "stock_movements"

    id: Mapped[int] = mapped_column(Integer, primary_key=True, index=True)
    dataset_mode: Mapped[str] = mapped_column(String(20), nullable=False, index=True)
    product_id: Mapped[str] = mapped_column(String(100), nullable=False, index=True)
    product_name: Mapped[str] = mapped_column(String(255), nullable=False)
    movement_type: Mapped[str] = mapped_column(String(20), nullable=False)
    quantity: Mapped[int] = mapped_column(Integer, nullable=False)
    before_stock: Mapped[int] = mapped_column(Integer, nullable=False)
    after_stock: Mapped[int] = mapped_column(Integer, nullable=False)
    note: Mapped[str] = mapped_column(String(500), nullable=False, default="")
    created_at: Mapped[datetime] = mapped_column(DateTime, default=datetime.utcnow, nullable=False)


class HiddenInventoryProduct(Base):
    """Dataset-scoped tombstones so deleted CSV products stay deleted in API views."""
    __tablename__ = "hidden_inventory_products"
    __table_args__ = (UniqueConstraint("dataset_mode", "product_id", name="uq_hidden_mode_product"),)

    id: Mapped[int] = mapped_column(Integer, primary_key=True, index=True)
    dataset_mode: Mapped[str] = mapped_column(String(20), nullable=False, index=True)
    product_id: Mapped[str] = mapped_column(String(100), nullable=False)


class AppSettings(Base):
    __tablename__ = "app_settings"

    id: Mapped[int] = mapped_column(Integer, primary_key=True, default=1)
    organization: Mapped[str] = mapped_column(String(255), nullable=False, default="StockAI Retail Pvt Ltd")
    admin_email: Mapped[str] = mapped_column(String(255), nullable=False, default="admin@stockai.io")
    default_safety_stock_percent: Mapped[float] = mapped_column(Float, nullable=False, default=40)
    default_supplier_lead_time_days: Mapped[int] = mapped_column(Integer, nullable=False, default=5)
    auto_generate_restock_orders: Mapped[bool] = mapped_column(Boolean, nullable=False, default=False)
    low_stock_email_alerts: Mapped[bool] = mapped_column(Boolean, nullable=False, default=True)
    updated_at: Mapped[datetime] = mapped_column(DateTime, default=datetime.utcnow, onupdate=datetime.utcnow, nullable=False)
