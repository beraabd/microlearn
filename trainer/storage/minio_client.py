"""
Client MinIO pour stocker et récupérer des modèles ML
"""

import io
import pickle
import json
from typing import Optional, Dict, Any, BinaryIO
from datetime import datetime, timedelta
import tempfile
import os

try:
    from minio import Minio
    from minio.error import S3Error
    import boto3
    from botocore.client import Config
except ImportError as e:
    print(f"⚠️  MinIO non installé: {e}")
    Minio = None

class MinIOClient:
    """Client pour interagir avec MinIO (stockage objet S3-compatible)"""
    
    def __init__(
        self,
        endpoint: str = "localhost:9000",
        access_key: str = "minioadmin",
        secret_key: str = "minioadmin",
        secure: bool = False
    ):
        """
        Initialise le client MinIO
        
        Args:
            endpoint: URL du serveur MinIO (ex: localhost:9000)
            access_key: Clé d'accès
            secret_key: Clé secrète
            secure: Utiliser HTTPS (False pour développement)
        """
        if Minio is None:
            raise ImportError("Le package 'minio' n'est pas installé")
        
        self.endpoint = endpoint
        self.client = Minio(
            endpoint=endpoint,
            access_key=access_key,
            secret_key=secret_key,
            secure=secure
        )
        
        # Initialise aussi un client boto3 (alternative)
        self.boto_client = boto3.client(
            's3',
            endpoint_url=f"http://{endpoint}" if not secure else f"https://{endpoint}",
            aws_access_key_id=access_key,
            aws_secret_access_key=secret_key,
            config=Config(signature_version='s3v4')
        )
        
        # Buckets par défaut
        self.buckets = {
            "models": "ml-models",
            "datasets": "ml-datasets",
            "checkpoints": "ml-checkpoints",
            "reports": "ml-reports"
        }
        
        self._ensure_buckets()
        print(f"✅ MinIO client initialisé: {endpoint}")
    
    def _ensure_buckets(self):
        """Crée les buckets s'ils n'existent pas"""
        for bucket_name in self.buckets.values():
            if not self.client.bucket_exists(bucket_name):
                self.client.make_bucket(bucket_name)
                print(f"   📦 Bucket créé: {bucket_name}")
    
    # ========== OPÉRATIONS SUR LES MODÈLES ==========
    
    def save_model(
        self,
        model_object: Any,
        model_id: str,
        model_type: str,
        metadata: Optional[Dict[str, Any]] = None,
        format: str = "pickle"  # "pickle", "joblib", "onnx", "tensorflow"
    ) -> str:
        """
        Sauvegarde un modèle ML dans MinIO
        
        Args:
            model_object: Le modèle ML à sauvegarder
            model_id: ID unique du modèle
            model_type: Type de modèle (RandomForest, CNN, etc.)
            metadata: Métadonnées additionnelles
            format: Format de sérialisation
            
        Returns:
            Chemin MinIO du modèle sauvegardé
        """
        bucket = self.buckets["models"]
        
        # Crée le chemin
        timestamp = datetime.now().strftime("%Y%m%d_%H%M%S")
        object_name = f"{model_type}/{model_id}_{timestamp}.{format}"
        
        # Métadonnées
        model_metadata = {
            "model_id": model_id,
            "model_type": model_type,
            "saved_at": timestamp,
            "format": format,
            ** (metadata or {})
        }
        
        # Sérialise le modèle selon le format
        if format == "pickle":
            model_bytes = pickle.dumps(model_object)
        else:
            # Pour l'instant, on supporte seulement pickle
            # Tu pourrais ajouter d'autres formats plus tard
            model_bytes = pickle.dumps(model_object)
        
        # Sauvegarde dans MinIO
        self.client.put_object(
            bucket_name=bucket,
            object_name=object_name,
            data=io.BytesIO(model_bytes),
            length=len(model_bytes),
            content_type="application/octet-stream",
            metadata=model_metadata
        )
        
        # Sauvegarde aussi les métadonnées en JSON
        metadata_object_name = f"{model_type}/{model_id}_{timestamp}_metadata.json"
        metadata_bytes = json.dumps(model_metadata).encode('utf-8')
        
        self.client.put_object(
            bucket_name=bucket,
            object_name=metadata_object_name,
            data=io.BytesIO(metadata_bytes),
            length=len(metadata_bytes),
            content_type="application/json"
        )
        
        path = f"minio://{bucket}/{object_name}"
        print(f"💾 Modèle sauvegardé: {path}")
        
        return path
    
    def load_model(
        self,
        model_path: str,
        format: str = "pickle"
    ) -> Any:
        """
        Charge un modèle ML depuis MinIO
        
        Args:
            model_path: Chemin MinIO (minio://bucket/path)
            format: Format de sérialisation
            
        Returns:
            Le modèle ML désérialisé
        """
        # Parse le chemin MinIO
        if model_path.startswith("minio://"):
            path_parts = model_path[8:].split("/", 1)
            if len(path_parts) != 2:
                raise ValueError(f"Chemin MinIO invalide: {model_path}")
            bucket, object_name = path_parts
        else:
            # Assume que c'est déjà un object_name dans le bucket models
            bucket = self.buckets["models"]
            object_name = model_path
        
        # Télécharge l'objet
        try:
            response = self.client.get_object(bucket, object_name)
            model_bytes = response.read()
            response.close()
            response.release_conn()
        except S3Error as e:
            raise FileNotFoundError(f"Modèle non trouvé: {model_path} - {e}")
        
        # Désérialise selon le format
        if format == "pickle":
            return pickle.loads(model_bytes)
        else:
            # Pour l'instant, on supporte seulement pickle
            return pickle.loads(model_bytes)
    
    def save_checkpoint(
        self,
        checkpoint_data: Dict[str, Any],
        task_id: str,
        epoch: int,
        metrics: Optional[Dict[str, float]] = None
    ) -> str:
        """
        Sauvegarde un checkpoint d'entraînement
        
        Args:
            checkpoint_data: Données du checkpoint
            task_id: ID de la tâche d'entraînement
            epoch: Numéro d'epoch
            metrics: Métriques à ce checkpoint
            
        Returns:
            Chemin du checkpoint
        """
        bucket = self.buckets["checkpoints"]
        
        timestamp = datetime.now().strftime("%Y%m%d_%H%M%S")
        object_name = f"{task_id}/epoch_{epoch:04d}_{timestamp}.ckpt"
        
        # Ajoute les métadonnées
        checkpoint_data["_metadata"] = {
            "task_id": task_id,
            "epoch": epoch,
            "saved_at": timestamp,
            "metrics": metrics or {}
        }
        
        # Sauvegarde
        checkpoint_bytes = pickle.dumps(checkpoint_data)
        
        self.client.put_object(
            bucket_name=bucket,
            object_name=object_name,
            data=io.BytesIO(checkpoint_bytes),
            length=len(checkpoint_bytes),
            content_type="application/octet-stream"
        )
        
        path = f"minio://{bucket}/{object_name}"
        print(f"📎 Checkpoint sauvegardé (epoch {epoch}): {path}")
        
        return path
    
    def list_models(
        self,
        model_type: Optional[str] = None,
        limit: int = 100
    ) -> list:
        """
        Liste les modèles disponibles
        
        Args:
            model_type: Filtrer par type de modèle
            limit: Nombre maximum de résultats
            
        Returns:
            Liste des modèles avec métadonnées
        """
        bucket = self.buckets["models"]
        models = []
        
        try:
            objects = self.client.list_objects(
                bucket_name=bucket,
                prefix=model_type + "/" if model_type else "",
                recursive=True
            )
            
            for obj in objects:
                if obj.object_name.endswith(('.pkl', '.pickle', '.joblib', '.h5', '.pt')):
                    # Récupère les métadonnées
                    try:
                        stat = self.client.stat_object(bucket, obj.object_name)
                        models.append({
                            "name": obj.object_name,
                            "size": obj.size,
                            "last_modified": obj.last_modified,
                            "metadata": stat.metadata,
                            "path": f"minio://{bucket}/{obj.object_name}"
                        })
                    except S3Error:
                        continue
                    
                    if len(models) >= limit:
                        break
                        
        except S3Error as e:
            print(f"⚠️  Erreur liste modèles: {e}")
        
        return models
    
    def upload_dataset(
        self,
        file_path: str,
        dataset_id: str,
        dataset_type: str = "csv"
    ) -> str:
        """
        Upload un dataset vers MinIO
        
        Args:
            file_path: Chemin local du fichier
            dataset_id: ID du dataset
            dataset_type: Type de dataset (csv, parquet, json, etc.)
            
        Returns:
            Chemin MinIO du dataset
        """
        bucket = self.buckets["datasets"]
        
        # Crée le nom d'objet
        filename = os.path.basename(file_path)
        object_name = f"{dataset_id}/{filename}"
        
        # Upload le fichier
        self.client.fput_object(
            bucket_name=bucket,
            object_name=object_name,
            file_path=file_path,
            content_type=self._get_content_type(dataset_type)
        )
        
        path = f"minio://{bucket}/{object_name}"
        print(f"📁 Dataset uploadé: {path}")
        
        return path
    
    def download_file(
        self,
        minio_path: str,
        local_path: Optional[str] = None
    ) -> str:
        """
        Télécharge un fichier depuis MinIO
        
        Args:
            minio_path: Chemin MinIO
            local_path: Chemin local (si None, crée un fichier temporaire)
            
        Returns:
            Chemin local du fichier téléchargé
        """
        # Parse le chemin MinIO
        if minio_path.startswith("minio://"):
            path_parts = minio_path[8:].split("/", 1)
            if len(path_parts) != 2:
                raise ValueError(f"Chemin MinIO invalide: {minio_path}")
            bucket, object_name = path_parts
        else:
            raise ValueError("Le chemin doit commencer par 'minio://'")
        
        # Crée un chemin local si non fourni
        if local_path is None:
            temp_dir = tempfile.gettempdir()
            filename = object_name.replace("/", "_")
            local_path = os.path.join(temp_dir, filename)
        
        # Télécharge
        self.client.fget_object(
            bucket_name=bucket,
            object_name=object_name,
            file_path=local_path
        )
        
        print(f"📥 Fichier téléchargé: {local_path}")
        return local_path
    
    def get_presigned_url(
        self,
        minio_path: str,
        expires_hours: int = 24
    ) -> str:
        """
        Génère une URL pré-signée pour accéder à un fichier
        
        Args:
            minio_path: Chemin MinIO
            expires_hours: Durée de validité en heures
            
        Returns:
            URL pré-signée
        """
        # Parse le chemin MinIO
        if minio_path.startswith("minio://"):
            path_parts = minio_path[8:].split("/", 1)
            if len(path_parts) != 2:
                raise ValueError(f"Chemin MinIO invalide: {minio_path}")
            bucket, object_name = path_parts
        else:
            raise ValueError("Le chemin doit commencer par 'minio://'")
        
        # Génère l'URL
        url = self.client.presigned_get_object(
            bucket_name=bucket,
            object_name=object_name,
            expires=timedelta(hours=expires_hours)
        )
        
        return url
    
    def delete_model(self, minio_path: str) -> bool:
        """
        Supprime un modèle de MinIO
        
        Args:
            minio_path: Chemin MinIO du modèle
            
        Returns:
            True si supprimé, False sinon
        """
        try:
            if minio_path.startswith("minio://"):
                path_parts = minio_path[8:].split("/", 1)
                bucket, object_name = path_parts
            else:
                bucket = self.buckets["models"]
                object_name = minio_path
            
            self.client.remove_object(bucket, object_name)
            print(f"🗑️  Modèle supprimé: {minio_path}")
            return True
            
        except S3Error as e:
            print(f"⚠️  Erreur suppression modèle: {e}")
            return False
    
    # ========== MÉTHODES UTILITAIRES ==========
    
    def _get_content_type(self, file_type: str) -> str:
        """Retourne le content-type MIME pour un type de fichier"""
        content_types = {
            "csv": "text/csv",
            "json": "application/json",
            "parquet": "application/octet-stream",
            "pickle": "application/octet-stream",
            "txt": "text/plain",
            "png": "image/png",
            "jpg": "image/jpeg",
            "pdf": "application/pdf",
            "html": "text/html"
        }
        return content_types.get(file_type, "application/octet-stream")
    
    def health_check(self) -> Dict[str, Any]:
        """Vérifie la santé de la connexion MinIO"""
        try:
            # Liste les buckets pour tester la connexion
            buckets = self.client.list_buckets()
            
            # Vérifie l'espace disponible
            stats = {
                "status": "healthy",
                "endpoint": self.endpoint,
                "bucket_count": len(buckets),
                "buckets": [b.name for b in buckets],
                "timestamp": datetime.now().isoformat()
            }
            
            # Essaie de compter les objets dans le bucket models
            try:
                model_count = sum(1 for _ in self.client.list_objects(
                    self.buckets["models"],
                    recursive=True
                ))
                stats["model_count"] = model_count
            except:
                stats["model_count"] = 0
                
            return stats
            
        except Exception as e:
            return {
                "status": "unhealthy",
                "error": str(e),
                "timestamp": datetime.now().isoformat()
            }

# ========== CLIENT MOCK POUR LE DÉVELOPPEMENT ==========
class MockMinIOClient:
    """Client MinIO mock pour développement sans MinIO réel"""
    
    def __init__(self, *args, **kwargs):
        print("⚠️  Utilisation de MockMinIOClient (MinIO non disponible)")
        self.buckets = {
            "models": "ml-models",
            "datasets": "ml-datasets",
            "checkpoints": "ml-checkpoints",
            "reports": "ml-reports"
        }
        self.mock_storage = {}
    
    def save_model(self, model_object, model_id, model_type, **kwargs):
        """Simule la sauvegarde d'un modèle"""
        path = f"minio://{self.buckets['models']}/{model_type}/{model_id}_mock.pkl"
        print(f"💾 [MOCK] Modèle sauvegardé: {path}")
        
        # Stocke en mémoire (pour le mock)
        key = f"{model_type}/{model_id}"
        self.mock_storage[key] = {
            "model": model_object,
            "path": path,
            "metadata": kwargs.get("metadata", {})
        }
        
        return path
    
    def load_model(self, model_path, **kwargs):
        """Simule le chargement d'un modèle"""
        print(f"📥 [MOCK] Chargement modèle: {model_path}")
        
        # Pour le mock, retourne un modèle factice
        class MockModel:
            def predict(self, X):
                import numpy as np
                return np.random.rand(len(X))
        
        return MockModel()
    
    def save_checkpoint(self, checkpoint_data, task_id, epoch, **kwargs):
        """Simule la sauvegarde d'un checkpoint"""
        path = f"minio://{self.buckets['checkpoints']}/{task_id}/epoch_{epoch}_mock.ckpt"
        print(f"📎 [MOCK] Checkpoint sauvegardé: {path}")
        return path
    
    def list_models(self, **kwargs):
        """Simule la liste des modèles"""
        return [
            {
                "name": "RandomForest/model_123_mock.pkl",
                "path": "minio://ml-models/RandomForest/model_123_mock.pkl",
                "size": 1024,
                "last_modified": datetime.now().isoformat()
            }
        ]
    
    def health_check(self):
        """Simule la vérification de santé"""
        return {
            "status": "healthy",
            "message": "Mock MinIO Client",
            "timestamp": datetime.now().isoformat()
        }
    
    # Autres méthodes mock...
    def upload_dataset(self, *args, **kwargs):
        return f"minio://{self.buckets['datasets']}/mock_dataset.csv"
    
    def get_presigned_url(self, *args, **kwargs):
        return "http://mock-url.example.com"
    
    def delete_model(self, *args, **kwargs):
        return True

# ========== FACTORY POUR CRÉER LE CLIENT ==========
def create_minio_client(
    endpoint: Optional[str] = None,
    access_key: Optional[str] = None,
    secret_key: Optional[str] = None,
    use_mock: bool = False
):
    """
    Factory pour créer un client MinIO ou un mock
    
    Args:
        use_mock: Si True, crée un client mock (pour développement)
    """
    if use_mock or Minio is None:
        print("🔧 Création d'un client MinIO mock")
        return MockMinIOClient()
    
    # Valeurs par défaut
    endpoint = endpoint or "localhost:9000"
    access_key = access_key or "minioadmin"
    secret_key = secret_key or "minioadmin"
    
    try:
        client = MinIOClient(
            endpoint=endpoint,
            access_key=access_key,
            secret_key=secret_key,
            secure=False
        )
        return client
    except Exception as e:
        print(f"⚠️  Échec création client MinIO: {e}")
        print("🔧 Fallback vers client mock")
        return MockMinIOClient()