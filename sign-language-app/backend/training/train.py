import torch
import torch.nn as nn
import torch.optim as optim
import os
import sys

# Append parent dir to allow importing model
sys.path.append(os.path.join(os.path.dirname(__file__), '..', 'app'))
from models.temporal_classifier import SignLSTM
from config import VOCAB

def train_mvp_model(epochs=50):
    """
    Dummy training loop for the MVP. In a real scenario, we load the NumPy
    archives extracted by 'extract_landmarks.py', build a DataLoader, and train
    a PyTorch LSTM over the padded sequences.
    """
    print("Initializing MVP Model...")
    model = SignLSTM(input_size=225, hidden_size=64, num_classes=len(VOCAB))
    optimizer = optim.Adam(model.parameters(), lr=0.001)
    criterion = nn.CrossEntropyLoss()

    print(f"Starting generic training loop for {epochs} epochs...")
    # This loop demonstrates where the real sequences would be processed.
    for epoch in range(1, epochs + 1):
        # Simulated batch output:
        # Pytorch shapes: (Batch, Seq_len, Features)
        dummy_inputs = torch.rand(4, 30, 225)
        dummy_labels = torch.randint(0, len(VOCAB), (4,))

        optimizer.zero_grad()
        outputs = model(dummy_inputs)
        loss = criterion(outputs, dummy_labels)
        loss.backward()
        optimizer.step()

        if epoch % 10 == 0:
            print(f"Epoch {epoch}/{epochs} | Loss: {loss.item():.4f}")

    print("Training complete. Saving checkpoint.")
    os.makedirs(os.path.join(os.path.dirname(__file__), '..', 'app', 'models', 'weights'), exist_ok=True)
    torch.save(model.state_dict(), os.path.join(os.path.dirname(__file__), '..', 'app', 'models', 'weights', 'mvp_lstm.pth'))
    print("Saved mvp_lstm.pth.")

if __name__ == "__main__":
    train_mvp_model()
