import numpy as np
import pytest
from src.data import load_data, prepare_features
from src.train import train_model
from src.evaluate import evaluate_model
from src.predict import predict
from sklearn.preprocessing import StandardScaler
from sklearn.cluster import KMeans

def test_data_module():
    # Assuming data/raw/points.csv exists
    filepath = "data/raw/points.csv"
    data = load_data(filepath)
    assert isinstance(data, np.ndarray)
    assert data.shape[1] == 2
    
    features, scaler = prepare_features(data)
    assert isinstance(features, np.ndarray)
    assert isinstance(scaler, StandardScaler)
    assert features.shape == data.shape

def test_train_model():
    # Dummy data
    features = np.random.randn(100, 2)
    model = train_model(features, n_clusters=3, random_state=42)
    assert isinstance(model, KMeans)
    assert model.n_clusters == 3

def test_evaluate_model():
    features = np.random.randn(100, 2)
    model = KMeans(n_clusters=3, random_state=42).fit(features)
    metrics = evaluate_model(model, features)
    
    assert isinstance(metrics, dict)
    assert "inertia" in metrics
    assert "silhouette_score" in metrics
    assert "n_clusters" in metrics
    assert metrics["n_clusters"] == 3

def test_predict_module():
    features = np.array([[1.0, 1.0], [2.0, 2.0], [10.0, 10.0], [11.0, 11.0]])
    scaler = StandardScaler()
    scaled_features = scaler.fit_transform(features)
    
    model = KMeans(n_clusters=2, random_state=42).fit(scaled_features)
    
    result = predict(model, scaler, lat=1.5, lng=1.5)
    
    assert isinstance(result, dict)
    assert "cluster" in result
    assert "distance_km" in result
    assert isinstance(result["cluster"], int)
    assert isinstance(result["distance_km"], float)
