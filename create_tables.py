try:
    from database import Base, engine
    from models import RestockOrder
except ImportError:
    from bkend.database import Base, engine
    from bkend.models import RestockOrder

Base.metadata.create_all(bind=engine)

print("Database tables created successfully")