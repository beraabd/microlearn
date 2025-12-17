"""
Repository pattern pour les opérations CRUD
"""

from sqlalchemy.orm import Session
from typing import List, Optional, Dict, Any
from datetime import datetime
from .models import TrainingTask, ModelVersion
import uuid

class TrainingRepository:
    """Repository pour les tâches d'entraînement"""
    
    @staticmethod
    def create_task(
        db: Session,
        task_id: str,
        model_type: str,
        dataset_id: str,
        hyperparameters: Optional[Dict] = None,
        created_by: Optional[str] = None,
        callback_url: Optional[str] = None,
        project_id: Optional[str] = None
    ) -> TrainingTask:
        """Crée une nouvelle tâche d'entraînement"""
        
        task = TrainingTask(
            task_id=task_id,
            model_type=model_type,
            dataset_id=dataset_id,
            hyperparameters=hyperparameters or {},
            created_by=created_by,
            callback_url=callback_url,
            project_id=project_id,
            status="PENDING"
        )
        
        db.add(task)
        db.commit()
        db.refresh(task)
        return task
    
    @staticmethod
    def get_task(db: Session, task_id: str) -> Optional[TrainingTask]:
        """Récupère une tâche par son ID"""
        return db.query(TrainingTask).filter(TrainingTask.task_id == task_id).first()
    
    @staticmethod
    def get_task_by_internal_id(db: Session, internal_id: str) -> Optional[TrainingTask]:
        """Récupère une tâche par son ID interne"""
        return db.query(TrainingTask).filter(TrainingTask.id == internal_id).first()
    
    @staticmethod
    def update_task_status(
        db: Session,
        task_id: str,
        status: str,
        progress: Optional[float] = None,
        error_message: Optional[str] = None
    ) -> Optional[TrainingTask]:
        """Met à jour le statut d'une tâche"""
        task = TrainingRepository.get_task(db, task_id)
        if not task:
            return None
        
        task.status = status
        
        if progress is not None:
            task.progress = progress
        
        if error_message:
            task.error_message = error_message
        
        if status == "RUNNING" and not task.started_at:
            task.started_at = datetime.utcnow()
        elif status in ["COMPLETED", "FAILED", "CANCELLED"] and not task.completed_at:
            task.completed_at = datetime.utcnow()
        
        db.commit()
        db.refresh(task)
        return task
    
    @staticmethod
    def update_task_metrics(
        db: Session,
        task_id: str,
        metrics: Dict[str, Any],
        model_path: Optional[str] = None
    ) -> Optional[TrainingTask]:
        """Met à jour les métriques d'une tâche"""
        task = TrainingRepository.get_task(db, task_id)
        if not task:
            return None
        
        task.metrics = metrics
        if model_path:
            task.model_path = model_path
        
        db.commit()
        db.refresh(task)
        return task
    
    @staticmethod
    def list_tasks(
        db: Session,
        skip: int = 0,
        limit: int = 100,
        status: Optional[str] = None,
        model_type: Optional[str] = None,
        created_by: Optional[str] = None
    ) -> List[TrainingTask]:
        """Liste les tâches avec filtres"""
        query = db.query(TrainingTask)
        
        if status:
            query = query.filter(TrainingTask.status == status)
        if model_type:
            query = query.filter(TrainingTask.model_type == model_type)
        if created_by:
            query = query.filter(TrainingTask.created_by == created_by)
        
        return query.order_by(TrainingTask.created_at.desc()).offset(skip).limit(limit).all()
    
    @staticmethod
    def delete_task(db: Session, task_id: str) -> bool:
        """Supprime une tâche"""
        task = TrainingRepository.get_task(db, task_id)
        if not task:
            return False
        
        db.delete(task)
        db.commit()
        return True

class ModelRepository:
    """Repository pour les versions de modèles"""
    
    @staticmethod
    def create_version(
        db: Session,
        training_task_id: str,
        model_id: str,
        model_type: str,
        storage_path: str,
        metrics: Optional[Dict] = None,
        description: Optional[str] = None
    ) -> ModelVersion:
        """Crée une nouvelle version de modèle"""
        
        # Trouver le numéro de version le plus récent
        latest_version = db.query(ModelVersion).filter(
            ModelVersion.model_id == model_id
        ).order_by(ModelVersion.version.desc()).first()
        
        version_number = 1
        if latest_version:
            version_number = latest_version.version + 1
        
        # Créer la nouvelle version
        model_version = ModelVersion(
            training_task_id=training_task_id,
            model_id=model_id,
            version=version_number,
            model_type=model_type,
            storage_path=storage_path,
            validation_metrics=metrics or {},
            description=description
        )
        
        db.add(model_version)
        db.commit()
        db.refresh(model_version)
        return model_version
    
    @staticmethod
    def get_latest_version(db: Session, model_id: str) -> Optional[ModelVersion]:
        """Récupère la dernière version d'un modèle"""
        return db.query(ModelVersion).filter(
            ModelVersion.model_id == model_id
        ).order_by(ModelVersion.version.desc()).first()
    
    @staticmethod
    def set_production_version(db: Session, model_id: str, version: int) -> bool:
        """Définit une version comme production"""
        # Désactiver toutes les versions production actuelles
        db.query(ModelVersion).filter(
            ModelVersion.model_id == model_id,
            ModelVersion.is_production == True
        ).update({"is_production": False})
        
        # Activer la nouvelle version
        result = db.query(ModelVersion).filter(
            ModelVersion.model_id == model_id,
            ModelVersion.version == version
        ).update({"is_production": True})
        
        db.commit()
        return result > 0