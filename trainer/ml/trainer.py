"""
🎯 Moteur d'entraînement ML réel avec scikit-learn
"""

import numpy as np
import pandas as pd
import pickle
import json
import time
from typing import Dict, Any, Optional, Tuple, Union
from datetime import datetime
import tempfile
import os

# Import scikit-learn
try:
    from sklearn.ensemble import RandomForestClassifier, RandomForestRegressor
    from sklearn.ensemble import GradientBoostingClassifier, GradientBoostingRegressor
    from sklearn.linear_model import LogisticRegression, LinearRegression
    from sklearn.tree import DecisionTreeClassifier, DecisionTreeRegressor
    from sklearn.svm import SVC, SVR
    from sklearn.neural_network import MLPClassifier, MLPRegressor
    
    from sklearn.model_selection import train_test_split, cross_val_score
    from sklearn.metrics import (
        accuracy_score, precision_score, recall_score, f1_score,
        mean_squared_error, mean_absolute_error, r2_score,
        classification_report, confusion_matrix, roc_auc_score
    )
    
    from sklearn.preprocessing import StandardScaler, LabelEncoder
    from sklearn.pipeline import Pipeline
    
    import joblib
    import numpy as np
    
    SKLEARN_AVAILABLE = True
    print("✅ scikit-learn importé avec succès")
    
except ImportError as e:
    print(f"⚠️  scikit-learn non disponible: {e}")
    SKLEARN_AVAILABLE = False
    # Définir des classes mock pour éviter les erreurs
    class MockModel:
        def fit(self, X, y): return self
        def predict(self, X): return np.random.rand(len(X))
        def predict_proba(self, X): return np.random.rand(len(X), 2)
    
    RandomForestClassifier = MockModel
    LogisticRegression = MockModel

class MLTrainer:
    """Entraîne de vrais modèles ML avec scikit-learn"""
    
    MODEL_MAPPING = {
        # Classification
        "RandomForest": {
            "class": RandomForestClassifier if SKLEARN_AVAILABLE else MockModel,
            "type": "classification",
            "default_params": {
                "n_estimators": 100,
                "max_depth": 10,
                "random_state": 42,
                "n_jobs": -1
            }
        },
        "XGBoost": {
            "class": GradientBoostingClassifier if SKLEARN_AVAILABLE else MockModel,
            "type": "classification",
            "default_params": {
                "n_estimators": 100,
                "learning_rate": 0.1,
                "max_depth": 6,
                "random_state": 42
            }
        },
        "LogisticRegression": {
            "class": LogisticRegression if SKLEARN_AVAILABLE else MockModel,
            "type": "classification",
            "default_params": {
                "C": 1.0,
                "max_iter": 1000,
                "random_state": 42,
                "solver": "lbfgs"
            }
        },
        "DecisionTree": {
            "class": DecisionTreeClassifier if SKLEARN_AVAILABLE else MockModel,
            "type": "classification",
            "default_params": {
                "max_depth": 10,
                "random_state": 42
            }
        },
        "SVM": {
            "class": SVC if SKLEARN_AVAILABLE else MockModel,
            "type": "classification",
            "default_params": {
                "C": 1.0,
                "kernel": "rbf",
                "probability": True,
                "random_state": 42
            }
        },
        
        # Regression
        "RandomForestRegressor": {
            "class": RandomForestRegressor if SKLEARN_AVAILABLE else MockModel,
            "type": "regression",
            "default_params": {
                "n_estimators": 100,
                "max_depth": 10,
                "random_state": 42,
                "n_jobs": -1
            }
        },
        "GradientBoostingRegressor": {
            "class": GradientBoostingRegressor if SKLEARN_AVAILABLE else MockModel,
            "type": "regression",
            "default_params": {
                "n_estimators": 100,
                "learning_rate": 0.1,
                "max_depth": 6,
                "random_state": 42
            }
        },
        "LinearRegression": {
            "class": LinearRegression if SKLEARN_AVAILABLE else MockModel,
            "type": "regression",
            "default_params": {}
        },
        "DecisionTreeRegressor": {
            "class": DecisionTreeRegressor if SKLEARN_AVAILABLE else MockModel,
            "type": "regression",
            "default_params": {
                "max_depth": 10,
                "random_state": 42
            }
        },
        "SVR": {
            "class": SVR if SKLEARN_AVAILABLE else MockModel,
            "type": "regression",
            "default_params": {
                "C": 1.0,
                "kernel": "rbf"
            }
        }
    }
    
    @classmethod
    def get_supported_models(cls, problem_type: Optional[str] = None) -> list:
        """Liste les modèles supportés"""
        if problem_type:
            return [
                name for name, info in cls.MODEL_MAPPING.items()
                if info["type"] == problem_type
            ]
        return list(cls.MODEL_MAPPING.keys())
    
    @classmethod
    def get_model_info(cls, model_name: str) -> Dict[str, Any]:
        """Retourne les infos d'un modèle spécifique"""
        if model_name not in cls.MODEL_MAPPING:
            raise ValueError(f"Modèle non supporté: {model_name}")
        
        info = cls.MODEL_MAPPING[model_name].copy()
        info["name"] = model_name
        
        # Ajoute description
        descriptions = {
            "RandomForest": "Forêt aléatoire pour classification",
            "XGBoost": "Gradient Boosting optimisé",
            "LogisticRegression": "Régression logistique",
            "DecisionTree": "Arbre de décision",
            "SVM": "Machines à vecteurs de support",
            "RandomForestRegressor": "Forêt aléatoire pour régression",
            "GradientBoostingRegressor": "Gradient Boosting pour régression",
            "LinearRegression": "Régression linéaire",
            "DecisionTreeRegressor": "Arbre de décision pour régression",
            "SVR": "SVM pour régression"
        }
        
        info["description"] = descriptions.get(model_name, "Modèle ML")
        info["suitable_for"] = cls._get_suitable_problems(model_name)
        
        if "class" in info:
            del info["class"]
            
        return info
    
    @staticmethod
    def _get_suitable_problems(model_name: str) -> list:
        """Retourne les problèmes adaptés à un modèle"""
        problem_map = {
            "classification": ["binary_classification", "multiclass_classification"],
            "regression": ["regression", "time_series_forecasting"]
        }
        
        model_type = MLTrainer.MODEL_MAPPING[model_name]["type"]
        return problem_map.get(model_type, ["general"])
    
    @classmethod
    def create_model(cls, model_name: str, hyperparameters: Dict[str, Any] = None):
        """
        Crée une instance de modèle scikit-learn
        
        Args:
            model_name: Nom du modèle (ex: "RandomForest")
            hyperparameters: Paramètres du modèle
            
        Returns:
            Instance du modèle scikit-learn
        """
        if model_name not in cls.MODEL_MAPPING:
            raise ValueError(f"Modèle non supporté: {model_name}")
        
        model_info = cls.MODEL_MAPPING[model_name]
        model_class = model_info["class"]
        
        # Fusionne les paramètres par défaut avec ceux fournis
        params = model_info["default_params"].copy()
        if hyperparameters:
            params.update(hyperparameters)
        
        # Crée l'instance du modèle
        try:
            model = model_class(**params)
            return model
        except Exception as e:
            raise ValueError(f"Erreur création modèle {model_name}: {str(e)}")
    
    @classmethod
    def train_model(
        cls,
        model_name: str,
        X_train: np.ndarray,
        y_train: np.ndarray,
        X_val: Optional[np.ndarray] = None,
        y_val: Optional[np.ndarray] = None,
        hyperparameters: Optional[Dict[str, Any]] = None
    ) -> Tuple[Any, Dict[str, Any]]:
        """
        Entraîne un modèle ML sur des données
        
        Args:
            model_name: Nom du modèle
            X_train: Features d'entraînement
            y_train: Labels d'entraînement
            X_val: Features de validation (optionnel)
            y_val: Labels de validation (optionnel)
            hyperparameters: Paramètres du modèle
            
        Returns:
            Tuple: (modèle entraîné, métriques)
        """
        print(f"🎯 Entraînement du modèle: {model_name}")
        
        # 1. Crée le modèle
        model = cls.create_model(model_name, hyperparameters)
        
        # 2. Entraîne le modèle
        start_time = time.time()
        model.fit(X_train, y_train)
        training_time = time.time() - start_time
        
        # 3. Prédictions
        y_pred_train = model.predict(X_train)
        
        # 4. Calcule les métriques
        metrics = cls._calculate_metrics(
            model_name=model_name,
            model=model,
            X_train=X_train,
            y_train=y_train,
            y_pred_train=y_pred_train,
            X_val=X_val,
            y_val=y_val,
            training_time=training_time
        )
        
        print(f"✅ Modèle entraîné en {training_time:.2f}s")
        print(f"   Métriques: {json.dumps(metrics, indent=2)}")
        
        return model, metrics
    
    @classmethod
    def _calculate_metrics(
        cls,
        model_name: str,
        model: Any,
        X_train: np.ndarray,
        y_train: np.ndarray,
        y_pred_train: np.ndarray,
        X_val: Optional[np.ndarray],
        y_val: Optional[np.ndarray],
        training_time: float
    ) -> Dict[str, Any]:
        """Calcule les métriques de performance"""
        
        model_info = cls.MODEL_MAPPING[model_name]
        problem_type = model_info["type"]
        
        metrics = {
            "training_time_seconds": round(training_time, 2),
            "training_samples": len(X_train),
            "model_name": model_name,
            "problem_type": problem_type
        }
        
        # Métriques d'entraînement
        if problem_type == "classification":
            metrics.update({
                "train_accuracy": round(accuracy_score(y_train, y_pred_train), 4),
                "train_precision": round(precision_score(y_train, y_pred_train, average='weighted', zero_division=0), 4),
                "train_recall": round(recall_score(y_train, y_pred_train, average='weighted', zero_division=0), 4),
                "train_f1": round(f1_score(y_train, y_pred_train, average='weighted', zero_division=0), 4)
            })
            
            # AUC-ROC si c'est une classification binaire et le modèle supporte predict_proba
            if len(np.unique(y_train)) == 2 and hasattr(model, "predict_proba"):
                try:
                    y_proba = model.predict_proba(X_train)[:, 1]
                    auc = roc_auc_score(y_train, y_proba)
                    metrics["train_auc_roc"] = round(auc, 4)
                except:
                    pass
        
        elif problem_type == "regression":
            metrics.update({
                "train_mse": round(mean_squared_error(y_train, y_pred_train), 4),
                "train_rmse": round(np.sqrt(mean_squared_error(y_train, y_pred_train)), 4),
                "train_mae": round(mean_absolute_error(y_train, y_pred_train), 4),
                "train_r2": round(r2_score(y_train, y_pred_train), 4)
            })
        
        # Métriques de validation si données disponibles
        if X_val is not None and y_val is not None:
            y_pred_val = model.predict(X_val)
            
            if problem_type == "classification":
                metrics.update({
                    "val_accuracy": round(accuracy_score(y_val, y_pred_val), 4),
                    "val_precision": round(precision_score(y_val, y_pred_val, average='weighted', zero_division=0), 4),
                    "val_recall": round(recall_score(y_val, y_pred_val, average='weighted', zero_division=0), 4),
                    "val_f1": round(f1_score(y_val, y_pred_val, average='weighted', zero_division=0), 4),
                    "validation_samples": len(X_val)
                })
            elif problem_type == "regression":
                metrics.update({
                    "val_mse": round(mean_squared_error(y_val, y_pred_val), 4),
                    "val_rmse": round(np.sqrt(mean_squared_error(y_val, y_pred_val)), 4),
                    "val_mae": round(mean_absolute_error(y_val, y_pred_val), 4),
                    "val_r2": round(r2_score(y_val, y_pred_val), 4),
                    "validation_samples": len(X_val)
                })
        
        # Cross-validation si assez de données
        if len(X_train) > 50 and SKLEARN_AVAILABLE:
            try:
                cv_scores = cross_val_score(model, X_train, y_train, cv=5, scoring='accuracy' if problem_type == 'classification' else 'r2')
                metrics["cross_val_mean"] = round(cv_scores.mean(), 4)
                metrics["cross_val_std"] = round(cv_scores.std(), 4)
            except:
                pass
        
        return metrics
    
    @classmethod
    def save_model(cls, model: Any, filepath: str, metadata: Optional[Dict] = None):
        """
        Sauvegarde un modèle sur disque
        
        Args:
            model: Modèle à sauvegarder
            filepath: Chemin du fichier
            metadata: Métadonnées additionnelles
        """
        # Crée le dossier si nécessaire
        os.makedirs(os.path.dirname(filepath), exist_ok=True)
        
        # Sauvegarde avec joblib (meilleur que pickle pour scikit-learn)
        joblib.dump(model, filepath)
        
        # Sauvegarde les métadonnées
        if metadata:
            metadata_path = filepath + ".metadata.json"
            with open(metadata_path, 'w') as f:
                json.dump(metadata, f, indent=2)
        
        print(f"💾 Modèle sauvegardé: {filepath}")
    
    @classmethod
    def load_model(cls, filepath: str) -> Tuple[Any, Optional[Dict]]:
        """
        Charge un modèle depuis disque
        
        Args:
            filepath: Chemin du fichier
            
        Returns:
            Tuple: (modèle, métadonnées)
        """
        # Charge le modèle
        model = joblib.load(filepath)
        
        # Essaie de charger les métadonnées
        metadata = None
        metadata_path = filepath + ".metadata.json"
        
        if os.path.exists(metadata_path):
            with open(metadata_path, 'r') as f:
                metadata = json.load(f)
        
        return model, metadata
    
    @classmethod
    def generate_sample_data(
        cls,
        problem_type: str = "classification",
        n_samples: int = 1000,
        n_features: int = 20,
        n_classes: int = 2
    ) -> Tuple[np.ndarray, np.ndarray]:
        """
        Génère des données d'exemple pour tester
        
        Args:
            problem_type: "classification" ou "regression"
            n_samples: Nombre d'échantillons
            n_features: Nombre de features
            n_classes: Nombre de classes (classification seulement)
            
        Returns:
            Tuple: (X, y)
        """
        np.random.seed(42)
        
        # Génère des features
        X = np.random.randn(n_samples, n_features)
        
        if problem_type == "classification":
            # Crée des coefficients pour une relation linéaire
            coefficients = np.random.randn(n_features)
            logits = X @ coefficients + np.random.randn(n_samples) * 0.5
            
            # Convertit en probabilités
            probs = 1 / (1 + np.exp(-logits))
            
            # Génère des labels
            if n_classes == 2:
                y = (probs > 0.5).astype(int)
            else:
                # Multi-classes
                y = np.random.randint(0, n_classes, n_samples)
                
        elif problem_type == "regression":
            # Relation linéaire avec bruit
            coefficients = np.random.randn(n_features)
            y = X @ coefficients + np.random.randn(n_samples) * 0.5
        else:
            raise ValueError(f"Type de problème non supporté: {problem_type}")
        
        return X, y
    
    @classmethod
    def create_model_card(cls, model_name: str, metrics: Dict[str, Any]) -> str:
        """
        Crée une fiche technique (model card) pour un modèle
        
        Args:
            model_name: Nom du modèle
            metrics: Métriques du modèle
            
        Returns:
            Fiche technique en markdown
        """
        model_info = cls.get_model_info(model_name)
        
        card = f"""# 📋 Fiche Technique - {model_name}

## 🎯 Informations Générales
- **Modèle**: {model_name}
- **Type de problème**: {model_info['type']}
- **Description**: {model_info.get('description', 'N/A')}
- **Problèmes adaptés**: {', '.join(model_info['suitable_for'])}

## 📊 Performances

### Métriques d'Entraînement
"""
        
        if model_info['type'] == 'classification':
            card += f"""
- **Accuracy**: {metrics.get('train_accuracy', 'N/A')}
- **Precision**: {metrics.get('train_precision', 'N/A')}
- **Recall**: {metrics.get('train_recall', 'N/A')}
- **F1-Score**: {metrics.get('train_f1', 'N/A')}
"""
            if 'train_auc_roc' in metrics:
                card += f"- **AUC-ROC**: {metrics['train_auc_roc']}\n"
        
        elif model_info['type'] == 'regression':
            card += f"""
- **MSE**: {metrics.get('train_mse', 'N/A')}
- **RMSE**: {metrics.get('train_rmse', 'N/A')}
- **MAE**: {metrics.get('train_mae', 'N/A')}
- **R²**: {metrics.get('train_r2', 'N/A')}
"""
        
        # Métriques de validation
        if any(k.startswith('val_') for k in metrics.keys()):
            card += "\n### Métriques de Validation\n"
            
            if model_info['type'] == 'classification':
                val_metrics = ['val_accuracy', 'val_precision', 'val_recall', 'val_f1']
            else:
                val_metrics = ['val_mse', 'val_rmse', 'val_mae', 'val_r2']
            
            for metric in val_metrics:
                if metric in metrics:
                    card += f"- **{metric[4:].replace('_', ' ').title()}**: {metrics[metric]}\n"
        
        # Informations techniques
        card += f"""
## ⚙️ Informations Techniques
- **Temps d'entraînement**: {metrics.get('training_time_seconds', 'N/A')} secondes
- **Échantillons d'entraînement**: {metrics.get('training_samples', 'N/A')}
- **Échantillons de validation**: {metrics.get('validation_samples', 'N/A')}
"""
        
        if 'cross_val_mean' in metrics:
            card += f"- **Cross-validation score**: {metrics['cross_val_mean']} ± {metrics['cross_val_std']}\n"
        
        card += f"""
## 📅 Métadonnées
- **Généré le**: {datetime.now().strftime('%Y-%m-%d %H:%M:%S')}
- **Version**: 1.0
"""
        
        return card

# ========== TEST DU MODULE ==========
if __name__ == "__main__":
    print("🧪 Test du module MLTrainer...")
    
    # Test avec données d'exemple
    X, y = MLTrainer.generate_sample_data(
        problem_type="classification",
        n_samples=100,
        n_features=10
    )
    
    # Split train/validation
    X_train, X_val, y_train, y_val = train_test_split(X, y, test_size=0.2, random_state=42)
    
    # Entraîne un modèle
    model, metrics = MLTrainer.train_model(
        model_name="RandomForest",
        X_train=X_train,
        y_train=y_train,
        X_val=X_val,
        y_val=y_val,
        hyperparameters={"n_estimators": 50, "max_depth": 5}
    )
    
    print(f"\n✅ Test réussi!")
    print(f"📊 Métriques: {json.dumps(metrics, indent=2)}")
    
    # Génère une fiche technique
    card = MLTrainer.create_model_card("RandomForest", metrics)
    print(f"\n📋 Fiche technique:\n{card}")