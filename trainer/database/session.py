"""
Configuration de la session de base de données
"""

from sqlalchemy import create_engine
from sqlalchemy.orm import sessionmaker, Session
import os
from typing import Generator

# URL de la base de données
# Pour développement: SQLite (fichier local)
# Pour production: PostgreSQL
DATABASE_URL = os.getenv(
    "DATABASE_URL", 
    "sqlite:///./trainer.db"  # Fichier SQLite local
)

# Crée le moteur SQLAlchemy
engine = create_engine(
    DATABASE_URL,
    connect_args={"check_same_thread": False} if "sqlite" in DATABASE_URL else {}
)

# Crée la session factory
SessionLocal = sessionmaker(autocommit=False, autoflush=False, bind=engine)

def get_db() -> Generator[Session, None, None]:
    """
    Dependency pour FastAPI qui fournit une session DB
    Utilisation: 
        db = Depends(get_db)
    """
    db = SessionLocal()
    try:
        yield db
    finally:
        db.close()

def create_tables():
    """Crée toutes les tables dans la base de données"""
    from .models import Base
    Base.metadata.create_all(bind=engine)
    print(f"✅ Tables créées dans: {DATABASE_URL}")

def init_database():
    """Initialise la base de données (appelé au démarrage)"""
    create_tables()