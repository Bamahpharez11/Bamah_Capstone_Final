import pandas as pd
import numpy as np
import pickle
import os
import torch
from sklearn.model_selection import train_test_split
from sklearn.ensemble import RandomForestClassifier
from sklearn.metrics import accuracy_score

MODEL_PATH = os.path.abspath(os.path.join(os.path.dirname(__file__), '..', 'models', 'weights', 'static_classifier.pkl'))
DATA_PATH = os.path.abspath(os.path.join(os.path.dirname(__file__), '..', '..', 'data', 'gsl_dataset.csv'))

class StaticSignClassifier:
    def __init__(self, model_path=MODEL_PATH):
        self.model_path = model_path
        self.model = None
        self.load_model()

    def load_model(self):
        if os.path.exists(self.model_path):
            with open(self.model_path, 'rb') as f:
                self.model = pickle.load(f)
            print(f"Static Model loaded successfully from {self.model_path}")
            return True
        print(f"Static Model file NOT found at {self.model_path}")
        return False

    def train(self, data_path=DATA_PATH):
        if not os.path.exists(data_path):
            print(f"Dataset not found at {data_path}")
            return False

        print("Loading static dataset...")
        try:
            df = pd.read_csv(data_path)
            y = df.iloc[:, 0].values  # Labels
            X = df.iloc[:, 1:].values # Features (63 coords)
        except Exception as e:
            print(f"Error loading static data: {e}")
            return False

        X_train, X_test, y_train, y_test = train_test_split(X, y, test_size=0.2, random_state=42)

        print("Training Random Forest Classifier (Static)...")
        self.model = RandomForestClassifier(n_estimators=100, random_state=42)
        self.model.fit(X_train, y_train)

        y_pred = self.model.predict(X_test)
        accuracy = accuracy_score(y_test, y_pred)
        print(f"Static Model trained! Accuracy: {accuracy * 100:.2f}%")
        
        os.makedirs(os.path.dirname(self.model_path), exist_ok=True)
        with open(self.model_path, 'wb') as f:
            pickle.dump(self.model, f)
        print(f"Static Model saved to {self.model_path}")
        return True

    def predict(self, landmarks, threshold=0.7):
        """
        landmarks: list or array of 63 coordinates
        """
        if self.model is None:
            if not self.load_model():
                return "Uninitialized", 0
        
        # Ensure we have a 1D array of 63 elements
        landmarks = np.array(landmarks).flatten()
        if len(landmarks) != 63:
            return "Invalid Input", 0

        # Check probability
        probs = self.model.predict_proba([landmarks])[0]
        max_prob = np.max(probs)
        
        if max_prob < threshold:
            return "Uncertain", max_prob

        prediction = self.model.predict([landmarks])[0]
        return str(prediction), float(max_prob)
