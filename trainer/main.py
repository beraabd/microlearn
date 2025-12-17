"""
🎯 TRAINER MICROSERVICE - Version 2.0
Avec base de données SQLite/PostgreSQL
"""

import time
import uuid
import json

from ml.trainer import MLTrainer
from config import Config
from storage.minio_client import create_minio_client
import asyncio
from typing import Optional, Dict, Any, List
from datetime import datetime
from contextlib import asynccontextmanager

print("=" * 60)
print("🚀 MICROLEARN - TRAINER SERVICE v2.0")
print("📡 Initialisation avec base de données...")
print("=" * 60)


# ========== INITIALISATION MINIO ==========
print("🔧 Initialisation MinIO...")
minio_client = create_minio_client(
    endpoint=Config.MINIO_ENDPOINT,
    access_key=Config.MINIO_ACCESS_KEY,
    secret_key=Config.MINIO_SECRET_KEY,
    use_mock=Config.USE_MOCK_MINIO
)

# Affiche la configuration
Config.print_config()
# ========== IMPORTS ==========
try:
    from fastapi import FastAPI, HTTPException, BackgroundTasks, Query, Depends
    from fastapi.responses import JSONResponse
    from fastapi.middleware.cors import CORSMiddleware
    from pydantic import BaseModel, Field, validator
    import uvicorn
    
    # Import de notre base de données
    from database.session import init_database, get_db, Session
    from database.repository import TrainingRepository, ModelRepository
    from database.models import TrainingTask as DBTrainingTask
    
    # Import du moteur ML réel
    from ml.trainer import MLTrainer as CoreMLTrainer
    
    print("✅ Toutes les dépendances importées")
    
except ImportError as e:
    print(f"❌ Import error: {e}")
    print("🔧 Installez: pip install -r requirements.txt")
    input("Appuyez sur Entrée pour quitter...")
    exit(1)

# ========== LIFESPAN MANAGEMENT ==========
@asynccontextmanager
async def lifespan(app: FastAPI):
    """Gère le cycle de vie de l'application"""
    # Démarrage
    print("🔄 Initialisation de la base de données...")
    init_database()
    print("✅ Base de données initialisée")
    
    yield  # L'application tourne ici
    
    # Arrêt
    print("🛑 Arrêt du Trainer Service...")
    # Nettoyage si nécessaire

# ========== CONFIGURATION FASTAPI ==========
app = FastAPI(
    title="Trainer Microservice",
    description="Service d'entraînement distribué de modèles ML avec base de données",
    version="2.0.0",
    docs_url="/docs",
    redoc_url="/redoc",
    lifespan=lifespan
)

# Configuration CORS (pour le Dashboard)
app.add_middleware(
    CORSMiddleware,
    allow_origins=["*"],  # En prod, spécifier les origines
    allow_credentials=True,
    allow_methods=["*"],
    allow_headers=["*"],
)

# ========== MODÈLES PYDANTIC ==========
class TrainingRequest(BaseModel):
    """Données requises pour démarrer un entraînement"""
    model_type: str = Field(..., min_length=1, max_length=50, description="Type de modèle")
    dataset_id: str = Field(..., min_length=1, max_length=100, description="ID du dataset")
    hyperparameters: Optional[Dict[str, Any]] = Field(default_factory=dict)
    callback_url: Optional[str] = Field(None, max_length=500)
    created_by: Optional[str] = Field(None, max_length=100, description="ID de l'utilisateur/orchestrator")
    project_id: Optional[str] = Field(None, max_length=100)
    
    @validator('model_type')
    def validate_model_type(cls, v):
        supported_models = ["RandomForest", "XGBoost", "LogisticRegression", 
                          "DecisionTree", "CNN", "LSTM", "SVM"]
        if v not in supported_models:
            raise ValueError(f"Modèle non supporté. Supportés: {supported_models}")
        return v
    
    class Config:
        schema_extra = {
            "example": {
                "model_type": "RandomForest",
                "dataset_id": "clients_churn_2024",
                "hyperparameters": {"n_estimators": 100, "max_depth": 10},
                "callback_url": "http://orchestrator:8080/callback/training_completed",
                "created_by": "user_123",
                "project_id": "project_456"
            }
        }

class TrainingTaskResponse(BaseModel):
    """Réponse pour une tâche d'entraînement"""
    task_id: str
    status: str
    model_type: str
    dataset_id: str
    progress: float
    created_at: str
    started_at: Optional[str] = None
    completed_at: Optional[str] = None
    metrics: Optional[Dict[str, float]] = None
    model_path: Optional[str] = None
    error_message: Optional[str] = None
    
    class Config:
        orm_mode = True

# ========== FONCTIONS DE TRAVAIL ML (SIMULATION) ==========
class MLTrainer:
    """Wrapper autour du vrai moteur ML"""
    
    @staticmethod
    def get_supported_models() -> List[str]:
        """Délègue à CoreMLTrainer"""
        return CoreMLTrainer.get_supported_models()

    @staticmethod
    def get_default_hyperparameters(model_type: str) -> Dict[str, Any]:
        """Délègue à CoreMLTrainer"""
        try:
            info = CoreMLTrainer.get_model_info(model_type)
            return info.get("default_params", {})
        except ValueError:
            return {}
            
    @staticmethod
    def get_model_info(model_name: str) -> Dict[str, Any]:
        """Wrapper pour get_model_info"""
        return CoreMLTrainer.get_model_info(model_name)
    
    @staticmethod
    async def train_model(
        task_id: str,
        model_name: str,
        dataset_id: str,
        hyperparameters: Dict[str, Any],
        db: Session
    ):
        """
        Entraîne un VRAI modèle ML avec scikit-learn
        """
        try:
            print(f"🎯 Début entraînement ML réel pour {task_id}")
            
            # 1. Préparation
            TrainingRepository.update_task_status(db, task_id, "RUNNING", progress=5)
            
            # 2. Génère ou charge des données
            # NOTE: Dans la version finale, on chargerait depuis MinIO
            # Pour l'instant, on génère des données d'exemple
            print(f"   📊 Génération données d'exemple...")
            
            # Détermine le type de problème
            try:
                model_info = CoreMLTrainer.get_model_info(model_name)
                problem_type = model_info.get("type", "classification")
            except ValueError:
                # Fallback si modèle inconnu
                problem_type = "classification"
            
            # Génère des données d'exemple
            X, y = CoreMLTrainer.generate_sample_data(
                problem_type=problem_type,
                n_samples=1000,
                n_features=20,
                n_classes=2 if problem_type == "classification" else 1
            )
            
            # Split train/validation
            from sklearn.model_selection import train_test_split
            X_train, X_val, y_train, y_val = train_test_split(
                X, y, test_size=0.2, random_state=42
            )
            
            TrainingRepository.update_task_status(db, task_id, "RUNNING", progress=20)
            
            # 3. Entraîne le modèle
            print(f"   🤖 Entraînement modèle {model_name}...")
            
            model, metrics = CoreMLTrainer.train_model(
                model_name=model_name,
                X_train=X_train,
                y_train=y_train,
                X_val=X_val,
                y_val=y_val,
                hyperparameters=hyperparameters
            )
            
            # 4. Sauvegarde le modèle localement d'abord
            import tempfile
            import os
            
            with tempfile.NamedTemporaryFile(suffix='.joblib', delete=False) as tmp:
                model_path = tmp.name
            
            # Sauvegarde avec métadonnées
            metadata = {
                "task_id": task_id,
                "model_name": model_name,
                "dataset_id": dataset_id,
                "hyperparameters": hyperparameters,
                "metrics": metrics,
                "trained_at": datetime.now().isoformat()
            }
            
            CoreMLTrainer.save_model(model, model_path, metadata)
            
            # 5. Upload vers MinIO
            print(f"   💾 Upload vers MinIO...")
            
            # Ouvre le fichier sauvegardé
            with open(model_path, 'rb') as f:
                model_data = f.read()
            
            # Crée un objet modèle mock pour MinIO (car notre client MinIO attend object ou file)
            model_object = {
                "model": model,
                "metadata": metadata,
                "model_type": model_name
            }
            
            # Sauvegarde dans MinIO
            minio_path = minio_client.save_model(
                model_object=model_object,
                model_id=task_id,
                model_type=model_name,
                metadata=metadata,
                format="pickle" 
            )
            
            # Nettoie le fichier temporaire
            os.unlink(model_path)
            
            TrainingRepository.update_task_status(db, task_id, "RUNNING", progress=95)
            
            # 6. Met à jour la base de données
            final_metrics = {
                **metrics,
                "model_path": minio_path,
                "model_size_mb": round(len(model_data) / (1024 * 1024), 2)
            }
            
            TrainingRepository.update_task_metrics(
                db, task_id,
                metrics=final_metrics,
                model_path=minio_path
            )
            
            TrainingRepository.update_task_status(db, task_id, "COMPLETED", progress=100)
            
            # 7. Crée une entrée dans le registre
            model_registry_id = f"{model_name}_{dataset_id}_{task_id[:8]}"
            ModelRepository.create_version(
                db=db,
                training_task_id=task_id,
                model_registry_id=model_registry_id, # corrected argument name if needed, assuming first arg is db, second task_id, third model_id
                model_id=model_registry_id,
                model_type=model_name,
                storage_path=minio_path,
                metrics=final_metrics,
                description=f"Modèle {model_name} entraîné sur données synthétiques"
            )
            
            # 8. Génère une fiche technique
            model_card = CoreMLTrainer.create_model_card(model_name, metrics)
            
            # Sauvegarde la fiche technique dans MinIO
            model_card_path = minio_client.save_model(
                model_object={"card": model_card},
                model_id=f"{task_id}_card",
                model_type="documentation",
                metadata={"type": "model_card", "task_id": task_id},
                format="json"
            )
            
            print(f"✅ {task_id}: Entraînement ML réel terminé!")
            print(f"   📍 Modèle: {minio_path}")
            print(f"   📋 Fiche technique: {model_card_path}")
            
        except Exception as e:
            print(f"❌ Erreur entraînement ML {task_id}: {str(e)}")
            import traceback
            traceback.print_exc()
            
            TrainingRepository.update_task_status(
                db, task_id, "FAILED", error_message=str(e)
            )

# ========== ENDPOINTS ML ADDITIONNELS ==========
@app.get("/ml/models/{model_name}/info")
async def get_model_info(model_name: str):
    """
    Obtient des informations détaillées sur un modèle ML
    """
    try:
        info = MLTrainer.get_model_info(model_name)
        return {
            "success": True,
            "model": info,
            "hyperparameters_default": info.get("default_params", {}),
            "example_usage": get_model_example_usage(model_name)
        }
    except ValueError as e:
        raise HTTPException(status_code=404, detail=str(e))

def get_model_example_usage(model_name: str) -> Dict[str, Any]:
    """Retourne un exemple d'utilisation du modèle"""
    examples = {
        "RandomForest": {
            "python_code": "from sklearn.ensemble import RandomForestClassifier...",
            "hyperparameters_example": {"n_estimators": 100, "max_depth": 10}
        }
    }
    return examples.get(model_name, {"python_code": "# N/A", "hyperparameters_example": {}})

@app.post("/ml/train/quick")
async def quick_train(
    model_name: str = Query(..., description="Nom du modèle"),
    problem_type: str = Query("classification", description="Type de problème"),
    n_samples: int = Query(1000, description="Nombre d'échantillons")
):
    """Entraînement rapide de test"""
    try:
        X, y = CoreMLTrainer.generate_sample_data(problem_type, n_samples)
        from sklearn.model_selection import train_test_split
        X_train, X_val, y_train, y_val = train_test_split(X, y, test_size=0.2)
        
        model, metrics = CoreMLTrainer.train_model(model_name, X_train, y_train, X_val, y_val)
        return {"success": True, "metrics": metrics}
    except Exception as e:
        raise HTTPException(status_code=500, detail=str(e))
    
@app.get("/")
async def root():
    """Page d'accueil avec statistiques"""
    return {
        "service": "Trainer Microservice",
        "version": "2.0.0",
        "status": "operational",
        "timestamp": datetime.now().isoformat(),
        "database": "active",
        "documentation": {
            "swagger": "/docs",
            "redoc": "/redoc"
        }
    }

@app.get("/health")
async def health_check(db: Session = Depends(get_db)):
    """Vérifie la santé du service et de la base de données"""
    try:
        # Test de la base de données
        db.execute("SELECT 1")
        db_status = "healthy"
    except Exception as e:
        db_status = f"unhealthy: {str(e)}"
    
    return {
        "status": "healthy",
        "timestamp": datetime.now().isoformat(),
        "components": {
            "api": "healthy",
            "database": db_status,
            "storage": "simulated"  # MinIO serait testé ici
        }
    }

@app.get("/models/supported")
async def get_supported_models():
    """Liste tous les modèles ML supportés"""
    trainer = MLTrainer()
    models = trainer.get_supported_models()
    
    result = []
    for model in models:
        result.append({
            "name": model,
            "category": get_model_category(model),
            "default_hyperparameters": trainer.get_default_hyperparameters(model),
            "suitable_for": get_suitable_problems(model)
        })
    
    return {"models": result}

def get_model_category(model: str) -> str:
    """Retourne la catégorie du modèle"""
    if model in ["RandomForest", "XGBoost", "DecisionTree"]:
        return "tree_based"
    elif model in ["LogisticRegression", "SVM"]:
        return "linear"
    elif model in ["CNN", "LSTM"]:
        return "neural"
    else:
        return "other"

def get_suitable_problems(model: str) -> List[str]:
    """Retourne les types de problèmes adaptés au modèle"""
    mapping = {
        "RandomForest": ["classification", "regression"],
        "XGBoost": ["classification", "regression", "ranking"],
        "LogisticRegression": ["binary_classification", "multiclass_classification"],
        "DecisionTree": ["classification", "regression"],
        "CNN": ["image_classification", "object_detection"],
        "LSTM": ["time_series", "text_classification", "sequence_prediction"],
        "SVM": ["classification", "regression", "outlier_detection"]
    }
    return mapping.get(model, ["general"])

@app.post("/train", response_model=Dict[str, Any])
async def start_training(
    request: TrainingRequest,
    background_tasks: BackgroundTasks,
    db: Session = Depends(get_db)
):
    """
    🎯 Démarrer un nouvel entraînement de modèle
    
    Cette endpoint est appelé par l'Orchestrator pour démarrer l'entraînement.
    L'entraînement s'exécute en arrière-plan dans un thread séparé.
    """
    
    # Génère un ID de tâche unique
    task_id = f"train_{uuid.uuid4().hex[:8]}"
    
    try:
        # 1. Crée la tâche dans la base de données
        task = TrainingRepository.create_task(
            db=db,
            task_id=task_id,
            model_type=request.model_type,
            dataset_id=request.dataset_id,
            hyperparameters=request.hyperparameters,
            created_by=request.created_by,
            callback_url=request.callback_url,
            project_id=request.project_id
        )
        
        print(f"📝 Tâche créée dans DB: {task_id}")
        
        # 2. Fusionne les hyperparamètres avec les valeurs par défaut
        trainer = MLTrainer()
        default_params = trainer.get_default_hyperparameters(request.model_type)
        final_hyperparameters = {**default_params, **(request.hyperparameters or {})}
        
        # 3. Lance l'entraînement en arrière-plan
        background_tasks.add_task(
            MLTrainer.train_model,
            task_id,
            request.model_type,
            request.dataset_id,
            final_hyperparameters,
            db
        )
        
        # 4. Réponse immédiate
        return JSONResponse(
            status_code=202,  # Accepted
            content={
                "success": True,
                "message": f"Entraînement {request.model_type} démarré avec succès",
                "task_id": task_id,
                "status": "RUNNING",
                "details": {
                    "model_type": request.model_type,
                    "dataset": request.dataset_id,
                    "hyperparameters_used": final_hyperparameters,
                    "estimated_duration": "Variable selon le modèle et la taille des données",
                    "monitor_url": f"/tasks/{task_id}",
                    "cancel_url": f"/tasks/{task_id}/cancel"
                },
                "metadata": {
                    "created_at": task.created_at.isoformat() if task.created_at else None,
                    "created_by": request.created_by,
                    "project_id": request.project_id
                }
            }
        )
        
    except Exception as e:
        print(f"❌ Erreur création tâche: {str(e)}")
        raise HTTPException(
            status_code=500,
            detail={
                "error": "TASK_CREATION_FAILED",
                "message": f"Échec création tâche: {str(e)}"
            }
        )

@app.get("/tasks", response_model=Dict[str, Any])
async def list_tasks(
    db: Session = Depends(get_db),
    status: Optional[str] = Query(None, description="Filtrer par statut"),
    model_type: Optional[str] = Query(None, description="Filtrer par type de modèle"),
    created_by: Optional[str] = Query(None, description="Filtrer par créateur"),
    skip: int = Query(0, ge=0, description="Offset pour pagination"),
    limit: int = Query(50, ge=1, le=100, description="Limite de résultats")
):
    """Lister toutes les tâches d'entraînement avec filtres et pagination"""
    
    tasks = TrainingRepository.list_tasks(
        db=db,
        skip=skip,
        limit=limit,
        status=status,
        model_type=model_type,
        created_by=created_by
    )
    
    # Convertit les objets SQLAlchemy en dictionnaires
    tasks_data = [task.to_dict() for task in tasks]
    
    # Compte total pour pagination
    total_query = db.query(DBTrainingTask)
    if status:
        total_query = total_query.filter(DBTrainingTask.status == status)
    if model_type:
        total_query = total_query.filter(DBTrainingTask.model_type == model_type)
    if created_by:
        total_query = total_query.filter(DBTrainingTask.created_by == created_by)
    
    total_count = total_query.count()
    
    return {
        "tasks": tasks_data,
        "pagination": {
            "total": total_count,
            "skip": skip,
            "limit": limit,
            "has_more": (skip + limit) < total_count
        },
        "filters": {
            "status": status,
            "model_type": model_type,
            "created_by": created_by
        },
        "statistics": {
            "total_tasks": total_count,
            "by_status": get_status_statistics(db)
        }
    }

@app.get("/tasks/{task_id}", response_model=TrainingTaskResponse)
async def get_task(
    task_id: str,
    db: Session = Depends(get_db)
):
    """Obtenir les détails d'une tâche spécifique"""
    
    task = TrainingRepository.get_task(db, task_id)
    
    if not task:
        raise HTTPException(
            status_code=404,
            detail={
                "error": "TASK_NOT_FOUND",
                "message": f"Tâche '{task_id}' non trouvée",
                "suggestion": "Vérifiez l'ID ou listez toutes les tâches avec GET /tasks"
            }
        )
    
    return TrainingTaskResponse.from_orm(task)

@app.delete("/tasks/{task_id}")
async def cancel_task(
    task_id: str,
    db: Session = Depends(get_db)
):
    """Annuler une tâche en cours d'exécution"""
    
    task = TrainingRepository.get_task(db, task_id)
    
    if not task:
        raise HTTPException(status_code=404, detail="Tâche non trouvée")
    
    if task.status not in ["PENDING", "RUNNING"]:
        raise HTTPException(
            status_code=400,
            detail=f"Impossible d'annuler une tâche en statut '{task.status}'"
        )
    
    # Met à jour le statut
    TrainingRepository.update_task_status(
        db, task_id, "CANCELLED", error_message="Annulée par l'utilisateur"
    )
    
    return {
        "success": True,
        "message": f"Tâche {task_id} annulée",
        "task_id": task_id,
        "status": "CANCELLED",
        "cancelled_at": datetime.now().isoformat()
    }

@app.get("/statistics")
async def get_statistics(db: Session = Depends(get_db)):
    """Obtenir des statistiques sur les entraînements"""
    
    # Statistiques par statut
    status_stats = get_status_statistics(db)
    
    # Statistiques par modèle
    model_stats_query = db.query(
        DBTrainingTask.model_type,
        db.func.count(DBTrainingTask.id).label('count'),
        db.func.avg(DBTrainingTask.progress).label('avg_progress')
    ).group_by(DBTrainingTask.model_type).all()
    
    model_stats = [
        {
            "model_type": stat[0],
            "count": stat[1],
            "avg_progress": float(stat[2]) if stat[2] else 0
        }
        for stat in model_stats_query
    ]
    
    # Tâches récentes
    recent_tasks = db.query(DBTrainingTask).order_by(
        DBTrainingTask.created_at.desc()
    ).limit(5).all()
    
    recent_tasks_data = [task.to_dict() for task in recent_tasks]
    
    return {
        "overall": {
            "total_tasks": sum(status_stats.values()),
            "success_rate": calculate_success_rate(db)
        },
        "by_status": status_stats,
        "by_model": model_stats,
        "recent_tasks": recent_tasks_data,
        "timestamp": datetime.now().isoformat()
    }

@app.get("/storage/health")
async def storage_health():
    """Vérifie la santé du stockage MinIO"""
    health_info = minio_client.health_check()
    return {
        "service": "minio_storage",
        **health_info
    }

@app.get("/storage/models")
async def list_stored_models(
    model_type: Optional[str] = Query(None, description="Type de modèle"),
    limit: int = Query(50, ge=1, le=100, description="Limite de résultats")
):
    """Liste les modèles stockés dans MinIO"""
    models = minio_client.list_models(
        model_type=model_type,
        limit=limit
    )
    
    return {
        "models": models,
        "count": len(models),
        "filters": {
            "model_type": model_type
        }
    }

@app.get("/storage/models/{model_path}/url")
async def get_model_url(
    model_path: str,
    expires_hours: int = Query(24, ge=1, le=168, description="Validité en heures")
):
    """
    Génère une URL pré-signée pour télécharger un modèle
    
    Args:
        model_path: Chemin MinIO (ex: RandomForest/model_123.pkl)
        expires_hours: Durée de validité de l'URL
    """
    full_path = f"minio://{minio_client.buckets['models']}/{model_path}"
    
    try:
        url = minio_client.get_presigned_url(
            minio_path=full_path,
            expires_hours=expires_hours
        )
        
        return {
            "model_path": full_path,
            "download_url": url,
            "expires_hours": expires_hours,
            "generated_at": datetime.now().isoformat()
        }
        
    except Exception as e:
        raise HTTPException(
            status_code=404,
            detail={
                "error": "MODEL_NOT_FOUND",
                "message": f"Modèle non trouvé: {model_path}",
                "details": str(e)
            }
        )

# ========== FONCTIONS UTILITAIRES ==========
def get_status_statistics(db: Session) -> Dict[str, int]:
    """Calcule les statistiques par statut"""
    stats = {}
    for status in ["PENDING", "RUNNING", "COMPLETED", "FAILED", "CANCELLED"]:
        count = db.query(DBTrainingTask).filter(DBTrainingTask.status == status).count()
        stats[status] = count
    return stats

def calculate_success_rate(db: Session) -> float:
    """Calcule le taux de réussite des entraînements"""
    completed = db.query(DBTrainingTask).filter(
        DBTrainingTask.status == "COMPLETED"
    ).count()
    
    failed = db.query(DBTrainingTask).filter(
        DBTrainingTask.status.in_(["FAILED", "CANCELLED"])
    ).count()
    
    total_finalized = completed + failed
    if total_finalized == 0:
        return 0.0
    
    return round(completed / total_finalized * 100, 2)

# ========== DÉMARRAGE ==========
if __name__ == "__main__":
    import argparse
    
    parser = argparse.ArgumentParser(description="Trainer Microservice v2.0")
    parser.add_argument("--port", type=int, default=8000, help="Port du serveur")
    parser.add_argument("--host", type=str, default="0.0.0.0", help="Host du serveur")
    parser.add_argument("--reload", action="store_true", help="Activer le reload")
    
    args = parser.parse_args()
    
    print("\n" + "=" * 60)
    print("🎯 TRAINER MICROSERVICE v2.0")
    print(f"   Host: {args.host}")
    print(f"   Port: {args.port}")
    print(f"   Database: SQLite (trainer.db)")
    print(f"   Reload: {args.reload}")
    print("=" * 60)
    print("\n📚 Endpoints disponibles:")
    print(f"   🏠 Accueil:        http://localhost:{args.port}/")
    print(f"   📖 Documentation:  http://localhost:{args.port}/docs")
    print(f"   🩺 Santé:          http://localhost:{args.port}/health")
    print(f"   🤖 Modèles:        http://localhost:{args.port}/models/supported")
    print(f"   📊 Statistiques:   http://localhost:{args.port}/statistics")
    print("=" * 60 + "\n")
    
    uvicorn.run(
        "main:app",
        host=args.host,
        port=args.port,
        reload=args.reload,
        log_level="info"
    )