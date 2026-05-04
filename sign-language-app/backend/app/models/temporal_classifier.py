import torch
import torch.nn as nn
from pydantic import BaseModel

class SignLSTM(nn.Module):
    """
    A simple LSTM to classify temporal sequences of MediaPipe landmarks.
    Expected Input: (batch, seq_len, 126) for hands/pose landmarks.
    Wait, MediaPipe hands: 2 * 21 * 3 = 126 coords. Pose: 33 * 3 = 99. Total = 225.
    Let's assume input_size=225 for MVP.
    """
    def __init__(self, input_size=225, hidden_size=64, num_layers=2, num_classes=10):
        super(SignLSTM, self).__init__()
        self.lstm = nn.LSTM(input_size, hidden_size, num_layers, batch_first=True)
        self.fc = nn.Linear(hidden_size, num_classes)

    def forward(self, x):
        # x shape: (batch, seq_len, input_size)
        out, _ = self.lstm(x)
        # Decode the hidden state of the last time step
        out = self.fc(out[:, -1, :])
        return out

# Placeholder for loaded model
# In production MVP, we'd load weights here:
# model = SignLSTM()
# model.load_state_dict(torch.load('weights.pth'))
# model.eval()
