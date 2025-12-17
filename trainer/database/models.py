"""
Modèles SQLAlchemy pour la base de données
"""

from sqlalchemy import Column, String, Integer, Float, JSON, DateTime, Text, Boolean
from sqlalchemy.ext.declarative import declarative_base
from sqlalchemy.sql import func
import uuid

Base = declarative_base()

def generate_uuid():
    return str(uuid.uuid4())

class TrainingTask(Base):
    """Table des tâches d'entraînement"""
    
    __tablename__ = "training_tasks"
    
    # Identifiants
    id = Column(String(36), primary_key=True, default=generate_uuid)
    task_id = Column(String(50), unique=True, nullable=False, index=True)
    
    # Métadonnées
    model_type = Column(String(50), nullable=False)  # "RandomForest", "XGBoost", etc.
    dataset_id = Column(String(100), nullable=False) # ID du dataset
    
    # Statut et progression
    status = Column(String(20), default="PENDING", nullable=False)  # PENDING, RUNNING, COMPLETED, FAILED, CANCELLED
    progress = Column(Float, default=0.0)  # 0.0 à 100.0
    error_message = Column(Text, nullable=True)
    
    # Paramètres
    hyperparameters = Column(JSON, default=dict)  # Dict des hyperparamètres
    config = Column(JSON, default=dict)  # Configuration additionnelle
    
    # Résultats
    metrics = Column(JSON, default=dict)  # {"accuracy": 0.92, "loss": 0.05}
    model_path = Column(String(500), nullable=True)  # "minio://models/model_123.pth"
    artifact_paths = Column(JSON, default=list)  # ["path1", "path2"]
    
    # Timestamps
    created_at = Column(DateTime(timezone=True), server_default=func.now())
    started_at = Column(DateTime(timezone=True), nullable=True)
    completed_at = Column(DateTime(timezone=True), nullable=True)
    updated_at = Column(DateTime(timezone=True), onupdate=func.now())
    
    # Références externes
    created_by = Column(String(100), nullable=True)  # ID utilisateur/orchestrator
    project_id = Column(String(100), nullable=True)
    callback_url = Column(String(500), nullable=True)
    
    def to_dict(self):
        """Convertit l'objet en dictionnaire"""
        return {
            "id": self.id,
            "task_id": self.task_id,
            "model_type": self.model_type,
            "dataset_id": self.dataset_id,
            "status": self.status,
            "progress": self.progress,
            "hyperparameters": self.hyperparameters,
            "metrics": self.metrics,
            "model_path": self.model_path,
            "created_at": self.created_at.isoformat() if self.created_at else None,
            "started_at": self.started_at.isoformat() if self.started_at else None,
            "completed_at": self.completed_at.isoformat() if self.completed_at else None,
            "error_message": self.error_message,
            "callback_url": self.callback_url
        }

class ModelVersion(Base):
    """Table des versions de modèles entraînés"""
    
    __tablename__ = "model_versions"
    
    id = Column(String(36), primary_key=True, default=generate_uuid)
    model_id = Column(String(100), nullable=False, index=True)  # ID unique du modèle
    version = Column(Integer, nullable=False)  # Version numéro
    training_task_id = Column(String(36), nullable=False)  # Lien vers la tâche
    
    # Métadonnées du modèle
    model_type = Column(String(50), nullable=False)
    model_format = Column(String(20), default="pytorch")  # pytorch, tensorflow, sklearn
    model_size_mb = Column(Float, nullable=True)
    
    # Performance
    test_accuracy = Column(Float, nullable=True)
    test_loss = Column(Float, nullable=True)
    validation_metrics = Column(JSON, default=dict)
    
    # Stockage
    storage_path = Column(String(500), nullable=False)  # Chemin dans MinIO/S3
    checksum = Column(String(64), nullable=True)  # Checksum pour intégrité
    
    # Metadata
    description = Column(Text, nullable=True)
    tags = Column(JSON, default=list)  # ["production", "churn-prediction"]
    
    created_at = Column(DateTime(timezone=True), server_default=func.now())
    is_production = Column(Boolean, default=False)
    
    # Relation (pas encore implémentée, mais préparée)
    # training_task = relationship("TrainingTask", back_populates="model_versions")