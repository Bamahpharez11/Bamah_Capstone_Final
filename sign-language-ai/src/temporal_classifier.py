import tensorflow as tf
from tensorflow.keras.models import Sequential
from tensorflow.keras.layers import LSTM, Dense, Dropout
from tensorflow.keras.utils import to_categorical
import numpy as np
import os

DATA_DIR = os.path.join(os.path.dirname(__file__), '..', 'data', 'sequences')
MODEL_PATH = os.path.join(os.path.dirname(__file__), '..', 'models', 'gsl_lstm_model.keras')
LABEL_PATH = os.path.join(os.path.dirname(__file__), '..', 'models', 'labels.npy')

class TemporalSignClassifier:
    def __init__(self, model_path=MODEL_PATH):
        self.model_path = model_path
        self.model = None
        self.labels = []
        self.load_model()

    def load_model(self):
        if os.path.exists(self.model_path) and os.path.exists(LABEL_PATH):
            self.model = tf.keras.models.load_model(self.model_path)
            self.labels = np.load(LABEL_PATH).tolist()
            print(f"LSTM Model loaded: {self.model_path}")
            return True
        return False

    def train(self, epochs=50):
        if not os.path.exists(DATA_DIR):
            print("No sequences found. Run data_collector first.")
            return False

        labels = [d for d in os.listdir(DATA_DIR) if os.path.isdir(os.path.join(DATA_DIR, d))]
        if len(labels) < 2:
            print("Need at least 2 classes for training.")
            return False

        X, y = [], []
        label_map = {label: i for i, label in enumerate(labels)}
        
        for label in labels:
            label_dir = os.path.join(DATA_DIR, label)
            for file in os.listdir(label_dir):
                if file.endswith('.npy'):
                    res = np.load(os.path.join(label_dir, file))
                    X.append(res)
                    y.append(label_map[label])

        X = np.array(X)
        y = to_categorical(y).astype(int)
        
        print(f"Training on {len(X)} samples across {len(labels)} classes...")
        
        model = Sequential([
            LSTM(64, return_sequences=True, activation='relu', input_shape=(30, 63)),
            LSTM(128, return_sequences=False, activation='relu'),
            Dense(64, activation='relu'),
            Dense(32, activation='relu'),
            Dense(len(labels), activation='softmax')
        ])

        model.compile(optimizer='Adam', loss='categorical_crossentropy', metrics=['categorical_accuracy'])
        model.fit(X, y, epochs=epochs)
        
        model.save(self.model_path)
        np.save(LABEL_PATH, np.array(labels))
        self.model = model
        self.labels = labels
        print(f"Model saved to {self.model_path}")
        return True

    def predict(self, sequence, threshold=0.6):
        """
        sequence: Array of shape (30, 63)
        """
        if self.model is None:
            return "Uninitialized", 0
        
        res = self.model.predict(np.expand_dims(sequence, axis=0), verbose=0)[0]
        max_idx = np.argmax(res)
        confidence = res[max_idx]
        
        if confidence < threshold:
            return "Uncertain", confidence
            
        return self.labels[max_idx], confidence

if __name__ == "__main__":
    classifier = TemporalSignClassifier()
    # classifier.train() # Uncomment to train if data exists
