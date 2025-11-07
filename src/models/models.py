# Model Definitions
"""
Advanced ML models for resume-job description matching.
Includes transformer-based models, ensemble methods, and explainability.
"""

import pickle
import numpy as np
from typing import Dict, List, Tuple, Optional
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.linear_model import LogisticRegression
from sklearn.ensemble import RandomForestClassifier, VotingClassifier, GradientBoostingClassifier
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import StandardScaler
from sklearn.metrics import accuracy_score, f1_score, precision_score, recall_score, roc_auc_score
from sentence_transformers import SentenceTransformer
import torch
import torch.nn as nn

from src.features.extractor import FeatureExtractor


class BaselineModel:
    """Baseline TF-IDF + Logistic Regression model."""
    
    def __init__(self):
        self.pipeline = Pipeline([
            ('tfidf', TfidfVectorizer(
                max_features=5000,
                ngram_range=(1, 2),
                stop_words='english',
                min_df=2,
                max_df=0.95
            )),
            ('classifier', LogisticRegression(
                max_iter=1000,
                random_state=42,
                class_weight='balanced'
            ))
        ])
    
    def train(self, resumes: List[str], job_descriptions: List[str], labels: List[int]):
        combined_texts = [f"{resume} {jd}" for resume, jd in zip(resumes, job_descriptions)]
        self.pipeline.fit(combined_texts, labels)
    
    def predict_proba(self, resume: str, job_description: str) -> float:
        combined_text = f"{resume} {job_description}"
        proba = self.pipeline.predict_proba([combined_text])[0]
        return float(proba[1])
    
    def save(self, filepath: str):
        with open(filepath, 'wb') as f:
            pickle.dump(self.pipeline, f)
    
    @staticmethod
    def load(filepath: str) -> 'BaselineModel':
        model = BaselineModel()
        with open(filepath, 'rb') as f:
            model.pipeline = pickle.load(f)
        return model


class TransformerModel:
    """Sentence-BERT based semantic similarity model."""
    
    def __init__(self, model_name: str = 'all-MiniLM-L6-v2'):
        self.model = SentenceTransformer(model_name)
        self.feature_extractor = FeatureExtractor()
        self.classifier = LogisticRegression(max_iter=1000, random_state=42, class_weight='balanced')
        self.scaler = StandardScaler()
        self.is_trained = False
    
    def train(self, resumes: List[str], job_descriptions: List[str], labels: List[int]):
        """Train the transformer-based model."""
        print("Extracting features...")
        features = []
        
        for resume, jd in zip(resumes, job_descriptions):
            # Semantic embeddings
            embeddings = self.model.encode([resume, jd])
            semantic_sim = np.dot(embeddings[0], embeddings[1]) / (
                np.linalg.norm(embeddings[0]) * np.linalg.norm(embeddings[1])
            )
            
            # Structured features
            structured = self.feature_extractor.extract_all_features(resume, jd)
            
            # Combine features
            feature_vector = [
                semantic_sim,
                structured['skill_overlap_ratio'],
                structured['experience_years'],
                structured['education_level'],
                structured['certifications_count'],
                structured['length_ratio']
            ]
            features.append(feature_vector)
        
        features = np.array(features)
        features_scaled = self.scaler.fit_transform(features)
        
        print("Training classifier...")
        self.classifier.fit(features_scaled, labels)
        self.is_trained = True
    
    def predict_proba(self, resume: str, job_description: str) -> float:
        """Predict match probability."""
        if not self.is_trained:
            raise ValueError("Model not trained. Call train() first.")
        
        # Semantic embeddings
        embeddings = self.model.encode([resume, job_description])
        semantic_sim = np.dot(embeddings[0], embeddings[1]) / (
            np.linalg.norm(embeddings[0]) * np.linalg.norm(embeddings[1])
        )
        
        # Structured features
        structured = self.feature_extractor.extract_all_features(resume, job_description)
        
        # Combine features
        feature_vector = np.array([[
            semantic_sim,
            structured['skill_overlap_ratio'],
            structured['experience_years'],
            structured['education_level'],
            structured['certifications_count'],
            structured['length_ratio']
        ]])
        
        feature_vector_scaled = self.scaler.transform(feature_vector)
        proba = self.classifier.predict_proba(feature_vector_scaled)[0]
        return float(proba[1])
    
    def save(self, filepath: str):
        """Save model components."""
        model_data = {
            'classifier': self.classifier,
            'scaler': self.scaler,
            'model_name': 'all-MiniLM-L6-v2',
            'is_trained': self.is_trained
        }
        with open(filepath, 'wb') as f:
            pickle.dump(model_data, f)
    
    @staticmethod
    def load(filepath: str) -> 'TransformerModel':
        """Load model components."""
        model = TransformerModel()
        with open(filepath, 'rb') as f:
            model_data = pickle.load(f)
        model.classifier = model_data['classifier']
        model.scaler = model_data['scaler']
        model.is_trained = model_data['is_trained']
        return model


class EnsembleModel:
    """Ensemble of multiple models with weighted voting."""
    
    def __init__(self):
        self.baseline = BaselineModel()
        self.transformer = TransformerModel()
        self.is_trained = False
    
    def train(self, resumes: List[str], job_descriptions: List[str], labels: List[int]):
        """Train all ensemble components."""
        print("Training baseline model...")
        self.baseline.train(resumes, job_descriptions, labels)
        
        print("Training transformer model...")
        self.transformer.train(resumes, job_descriptions, labels)
        
        self.is_trained = True
    
    def predict_proba(self, resume: str, job_description: str, weights: Tuple[float, float] = (0.4, 0.6)) -> float:
        """Ensemble prediction with weighted voting."""
        if not self.is_trained:
            raise ValueError("Model not trained. Call train() first.")
        
        baseline_score = self.baseline.predict_proba(resume, job_description)
        transformer_score = self.transformer.predict_proba(resume, job_description)
        
        # Weighted ensemble
        ensemble_score = weights[0] * baseline_score + weights[1] * transformer_score
        return ensemble_score
    
    def save(self, filepath_base: str):
        """Save ensemble components."""
        self.baseline.save(f"{filepath_base}_baseline.pkl")
        self.transformer.save(f"{filepath_base}_transformer.pkl")
    
    @staticmethod
    def load(filepath_base: str) -> 'EnsembleModel':
        """Load ensemble components."""
        ensemble = EnsembleModel()
        ensemble.baseline = BaselineModel.load(f"{filepath_base}_baseline.pkl")
        ensemble.transformer = TransformerModel.load(f"{filepath_base}_transformer.pkl")
        ensemble.is_trained = True
        return ensemble


class ModelRegistry:
    """Registry for managing multiple models."""
    
    def __init__(self):
        self.models: Dict[str, object] = {}
    
    def register(self, name: str, model: object):
        """Register a model."""
        self.models[name] = model
    
    def get(self, name: str) -> object:
        """Get a registered model."""
        if name not in self.models:
            raise ValueError(f"Model '{name}' not found. Available: {list(self.models.keys())}")
        return self.models[name]
    
    def list_models(self) -> List[str]:
        """List all registered models."""
        return list(self.models.keys())

