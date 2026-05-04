import os
from fastapi import FastAPI, HTTPException, WebSocket, WebSocketDisconnect
from fastapi.middleware.cors import CORSMiddleware
from pydantic import BaseModel
import json
import base64
import cv2
import numpy as np
import mediapipe as mp
from mediapipe.tasks import python
from mediapipe.tasks.python import vision
from .models.temporal_classifier import SignLSTM
from .services.linguistic import LinguisticEngine
from .services.heuristics import SignHeuristics
from .services.static_classifier import StaticSignClassifier
from .config import VOCAB
import torch

app = FastAPI(title="ASL Interpretation System API")

app.add_middleware(
    CORSMiddleware,
    allow_origins=["*"],
    allow_credentials=True,
    allow_methods=["*"],
    allow_headers=["*"],
)

# Active Mediapipe Context (Tasks API)
MODEL_PATH = os.path.abspath(os.path.join(os.path.dirname(__file__), '..', 'models', 'weights', 'holistic_landmarker.task'))

# VOCAB moved to .config

# Instantiate MVP Model (even if untrained, we want the pipeline to work end-to-end)
mvp_weights_path = os.environ.get("MODEL_PATH", "./models/weights/mvp_lstm.pth")
model = SignLSTM(input_size=225, hidden_size=64, num_classes=len(VOCAB))
if os.path.exists(mvp_weights_path):
    model.load_state_dict(torch.load(mvp_weights_path, map_location=torch.device('cpu')))
model.eval()

# Static Classifier (Random Forest)
static_classifier = StaticSignClassifier()

class TextToSignRequest(BaseModel):
    text: str

@app.get("/health")
def health_check():
    return {"status": "ok"}

@app.websocket("/ws/predict")
async def websocket_predict(websocket: WebSocket):
    await websocket.accept()
    # Sequence buffer holding the last N frames of landmarks
    sequence_len = 30
    sequence_buffer = []

    base_options = python.BaseOptions(model_asset_path=MODEL_PATH)
    options = vision.HolisticLandmarkerOptions(
        base_options=base_options,
        running_mode=vision.RunningMode.IMAGE
    )

    with vision.HolisticLandmarker.create_from_options(options) as landmarker:
        try:
            while True:
                data = await websocket.receive_text()
                
                # Payload format: "data:image/jpeg;base64,......."
                if "," in data:
                    b64_string = data.split(",")[1]
                else:
                    b64_string = data
                
                try:
                    img_data = base64.b64decode(b64_string)
                    np_arr = np.frombuffer(img_data, np.uint8)
                    frame = cv2.imdecode(np_arr, cv2.IMREAD_COLOR)
                except Exception as e:
                    print("Frame decode error:", e)
                    continue
                
                if frame is None:
                    continue

                # Run MediaPipe (Tasks API)
                mp_image = mp.Image(image_format=mp.ImageFormat.SRGB, data=cv2.cvtColor(frame, cv2.COLOR_BGR2RGB))
                results = landmarker.detect(mp_image)

                # Extract features identical to preprocessing script (33 pose + 21 LH + 21 RH = 225 coords)
                pose = np.array([[r.x, r.y, r.z] for r in results.pose_landmarks[0]]).flatten() if results.pose_landmarks else np.zeros(33 * 3)
                lh = np.array([[r.x, r.y, r.z] for r in results.left_hand_landmarks[0]]).flatten() if results.left_hand_landmarks else np.zeros(21 * 3)
                rh = np.array([[r.x, r.y, r.z] for r in results.right_hand_landmarks[0]]).flatten() if results.right_hand_landmarks else np.zeros(21 * 3)
                
                frame_features = np.concatenate([pose, lh, rh])

                # Maintain sliding window of sequences
                sequence_buffer.append(frame_features)
                if len(sequence_buffer) > sequence_len:
                    sequence_buffer.pop(0)

                # Predict only if we have full buffer
                if len(sequence_buffer) == sequence_len:
                    x = torch.FloatTensor(sequence_buffer).unsqueeze(0) # (1, seq_len, features)
                    with torch.no_grad():
                        out = model(x)
                        probs = torch.softmax(out, dim=1)
                        top_prob, top_class = torch.max(probs, dim=1)
                        
                        pred_word = VOCAB[top_class.item()]
                        conf = top_prob.item()

                        # 3. Handle Prediction vs Heuristics
                        final_translation = ""
                        
                        # Use heuristics if model is uncertain or for fallback
                        if conf < 0.5 or pred_word in ["A", "B", "C", "UNK"]:
                            # Try Static Classifier (RFC) first
                            hand_lms = results.right_hand_landmarks[0].landmark if results.right_hand_landmarks else (results.left_hand_landmarks[0].landmark if results.left_hand_landmarks else None)
                            if hand_lms:
                                # Static classifier expects [x,y,z] flat array
                                static_feat = np.array([[l.x, l.y, l.z] for l in hand_lms]).flatten()
                                s_pred, s_conf = static_classifier.predict(static_feat)
                                if s_conf > 0.6:
                                    pred_word = s_pred
                                    conf = s_conf
                                else:
                                    # Try heuristics as last resort
                                    heuristics = SignHeuristics()
                                    h_pred = heuristics.classify_gesture(hand_lms) or heuristics.classify_alphabet(hand_lms)
                                    if h_pred:
                                        pred_word = h_pred
                                        conf = 0.9

                        # 4. Update Linguistic Engine (Maintain Session)
                        if not hasattr(websocket, 'linguistic_engine'):
                            websocket.linguistic_engine = LinguisticEngine()
                        
                        if conf > 0.6 and pred_word != "UNK":
                            sentence = websocket.linguistic_engine.add_gloss(pred_word)
                            await websocket.send_json({
                                "translation": sentence, 
                                "gloss": pred_word,
                                "confidence": conf
                            })
                        else:
                            # Even if low confidence, send the current sentence state
                            current_sentence = websocket.linguistic_engine.get_translation()
                            await websocket.send_json({
                                "translation": current_sentence,
                                "confidence": 0.0
                            })
                            
        except WebSocketDisconnect:
            print("Client disconnected.")

@app.post("/text-to-sign")
def text_to_sign(req: TextToSignRequest):
    """
    Given an English text string:
    1. If the word is supported, queue its .mp4
    2. If unsupported, switch to fingerspelling its letters
    """
    text = req.text.upper()
    words = text.split()
    
    clips = []
    supported_words = ["HELLO", "THANK_YOU", "FRIEND", "PLEASE", "YES", "NO"]
    
    # Path is relative to the Next.js public directory
    # For now we'll serve the files via the next.js public structure
    # Wait, the Next.js assets need to be in frontend/public for typical access.
    # The MVP script wrote to sign-language-app/assets/sign_clips
    # Let's route the URLs to an endpoint on FASTAPI or assume they are copied
    # Let's write an asset static route below.
    for word in words:
        # Punctuation strip simple
        word = ''.join(c for c in word if c.isalpha())
        if not word:
            continue
            
        if word in supported_words:
            clips.append(f"/api/assets/sign_clips/{word.lower()}.mp4")
        else:
            # Fingerspell fallback
            for char in word:
                if char.isalpha():
                    clips.append(f"/api/assets/sign_clips/{char.lower()}.mp4")

    # If the sentence generates clips, return them
    return {"clips": clips}

from fastapi.staticfiles import StaticFiles
# Serve the assets statically directly via FastAPI to avoid frontend copy steps
ASSETS_DIR = os.path.abspath(os.path.join(os.path.dirname(__file__), '..', '..', 'assets'))
app.mount("/api/assets", StaticFiles(directory=ASSETS_DIR), name="assets")

if __name__ == "__main__":
    import uvicorn
    uvicorn.run(app, host="0.0.0.0", port=8000)
