"""
Configuration de l'application via variables d'environnement
"""

import os
from typing import Optional
from dotenv import load_dotenv

# Charge les variables d'environnement depuis .env
load_dotenv()

class Config:
    """Configuration de l'application"""
    
    # API
    API_HOST = os.getenv("API_HOST", "0.0.0.0")
    API_PORT = int(os.getenv("API_PORT", "8000"))
    API_RELOAD = os.getenv("API_RELOAD", "false").lower() == "true"
    
    # Base de données
    DATABASE_URL = os.getenv("DATABASE_URL", "sqlite:///./trainer.db")
    
    # MinIO
    MINIO_ENDPOINT = os.getenv("MINIO_ENDPOINT", "localhost:9000")
    MINIO_ACCESS_KEY = os.getenv("MINIO_ACCESS_KEY", "minioadmin")
    MINIO_SECRET_KEY = os.getenv("MINIO_SECRET_KEY", "minioadmin")
    MINIO_SECURE = os.getenv("MINIO_SECURE", "false").lower() == "true"
    USE_MOCK_MINIO = os.getenv("USE_MOCK_MINIO", "false").lower() == "true"
    
    # Modèles ML
    DEFAULT_MODEL_TYPE = os.getenv("DEFAULT_MODEL_TYPE", "RandomForest")
    SUPPORTED_MODELS = os.getenv("SUPPORTED_MODELS", "RandomForest,XGBoost,LogisticRegression,DecisionTree,CNN,LSTM,SVM").split(",")
    
    # Entraînement
    DEFAULT_EPOCHS = int(os.getenv("DEFAULT_EPOCHS", "10"))
    DEFAULT_BATCH_SIZE = int(os.getenv("DEFAULT_BATCH_SIZE", "32"))
    
    # Logging
    LOG_LEVEL = os.getenv("LOG_LEVEL", "INFO")
    
    @classmethod
    def validate(cls):
        """Valide la configuration"""
        errors = []
        
        # Valide MinIO
        if not cls.USE_MOCK_MINIO:
            if not cls.MINIO_ENDPOINT:
                errors.append("MINIO_ENDPOINT non configuré")
            if not cls.MINIO_ACCESS_KEY:
                errors.append("MINIO_ACCESS_KEY non configuré")
            if not cls.MINIO_SECRET_KEY:
                errors.append("MINIO_SECRET_KEY non configuré")
        
        if errors:
            raise ValueError(f"Erreurs de configuration: {', '.join(errors)}")
    
    @classmethod
    def print_config(cls):
        """Affiche la configuration (masque les secrets)"""
        print("=" * 50)
        print("🔧 CONFIGURATION TRAINER")
        print("=" * 50)
        print(f"API: {cls.API_HOST}:{cls.API_PORT}")
        print(f"Database: {cls.DATABASE_URL}")
        print(f"MinIO: {cls.MINIO_ENDPOINT} (Mock: {cls.USE_MOCK_MINIO})")
        print(f"Models supportés: {', '.join(cls.SUPPORTED_MODELS)}")
        print("=" * 50)

# Valide la configuration au chargement
Config.validate()