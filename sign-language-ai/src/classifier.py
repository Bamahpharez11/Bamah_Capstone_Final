import pandas as pd
import numpy as np
import pickle
import os
from sklearn.model_selection import train_test_split
from sklearn.ensemble import RandomForestClassifier
from sklearn.metrics import accuracy_score

DATA_PATH = os.path.join(os.path.dirname(__file__), '..', 'data', 'gsl_dataset.csv')
MODEL_PATH = os.path.join(os.path.dirname(__file__), '..', 'models', 'gsl_classifier.pkl')

class SignClassifier:
    def __init__(self, model_path=MODEL_PATH):
        self.model_path = model_path
        self.model = None
        self.load_model()

    def load_model(self):
        if os.path.exists(self.model_path):
            with open(self.model_path, 'rb') as f:
                self.model = pickle.load(f)
            print(f"Model loaded successfully from {self.model_path}")
            return True
        print(f"Model file NOT found at {self.model_path}")
        return False

    def train(self, data_path=DATA_PATH):
        if not os.path.exists(data_path):
            print("Dataset not found. Please collect data first.")
            return

        print("Loading dataset...")
        try:
            df = pd.read_csv(data_path)
            if df.empty or len(df) < 10:
                print("Insufficient data. Please record more samples (at least 10).")
                return False
                
            y = df.iloc[:, 0].values  # Labels
            if len(np.unique(y)) < 2:
                print("Insufficient classes. Please record at least TWO different signs.")
                return False

            X = df.iloc[:, 1:].values # Features (coordinates)
        except Exception as e:
            print(f"Error loading data: {e}")
            return False

        X_train, X_test, y_train, y_test = train_test_split(X, y, test_size=0.2, random_state=42)

        print("Training Random Forest Classifier...")
        self.model = RandomForestClassifier(n_estimators=100, random_state=42)
        self.model.fit(X_train, y_train)

        y_pred = self.model.predict(X_test)
        accuracy = accuracy_score(y_test, y_pred)
        print(f"Model trained! Accuracy: {accuracy * 100:.2f}%")
        with open(self.model_path, 'wb') as f:
            pickle.dump(self.model, f)
        print(f"Model saved to {self.model_path}")
        return True

    def predict(self, landmarks, threshold=0.7):
        """
        landmarks: list of 63 normalized coordinates (21 * 3)
        """
        if self.model is None:
            # Try loading again just in case
            if not self.load_model():
                return "Uninitialized", 0
        
        # Check probability
        probs = self.model.predict_proba([landmarks])[0]
        max_prob = np.max(probs)
        
        if max_prob < threshold:
            return "Uncertain", max_prob

        prediction = self.model.predict([landmarks])[0]
        # print(f"Classifier prediction: {prediction} (Confidence: {max_prob:.2f})")
        return prediction, max_prob

    def predict_proba(self, landmarks):
        if self.model is None:
            return None
        return self.model.predict_proba([landmarks])

if __name__ == "__main__":
    classifier = SignClassifier()
    classifier.train()
