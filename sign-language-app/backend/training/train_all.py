import sys
import os

# Get the absolute path to the backend directory
BACKEND_DIR = os.path.abspath(os.path.join(os.path.dirname(__file__), '..'))
sys.path.append(BACKEND_DIR)
sys.path.append(os.path.join(BACKEND_DIR, 'app'))

from services.static_classifier import StaticSignClassifier
from training.train import train_mvp_model

def train_paired_assignment():
    """
    Trains both the Static (Random Forest) and Dynamic (LSTM) models
    to ensure full system readiness.
    """
    print("=== Phase 1: Training Static Classifier (Random Forest) ===", flush=True)
    static_clf = StaticSignClassifier()
    success = static_clf.train()
    if success:
        print("Static training successful.", flush=True)
    else:
        print("Static training failed or dataset missing.", flush=True)

    print("\n=== Phase 2: Training Dynamic Classifier (LSTM) ===", flush=True)
    train_mvp_model(epochs=30)
    print("Dynamic training successful.", flush=True)

if __name__ == "__main__":
    train_paired_assignment()
