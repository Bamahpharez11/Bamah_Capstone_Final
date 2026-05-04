import cv2
import numpy as np
import os

OUTPUT_DIR = os.path.abspath(os.path.join(os.path.dirname(__file__), '..', '..', 'assets', 'sign_clips'))
os.makedirs(OUTPUT_DIR, exist_ok=True)

WORDS = ["HELLO", "THANK_YOU", "FRIEND", "PLEASE", "YES", "NO"]
LETTERS = [chr(i) for i in range(ord('A'), ord('Z')+1)]
ALL_TOKENS = WORDS + LETTERS

def create_clip(token):
    filepath = os.path.join(OUTPUT_DIR, f"{token.lower()}.mp4")
    # Create a simple video (30 frames, 30fps = 1 sec)
    fourcc = cv2.VideoWriter_fourcc(*'mp4v')
    out = cv2.VideoWriter(filepath, fourcc, 30, (640, 480))
    
    for i in range(30):
        # Create a black background
        frame = np.zeros((480, 640, 3), dtype=np.uint8)
        
        # Add visual "avatar" placeholder text
        cv2.putText(frame, f"[{token}]", (200, 240), cv2.FONT_HERSHEY_SIMPLEX, 2, (0, 255, 0), 5, cv2.LINE_AA)
        
        # Add a subtle animation (moving cursor)
        cv2.circle(frame, (100 + i*15, 300), 20, (0, 0, 255), -1)
        
        out.write(frame)
        
    out.release()
    print(f"Generated {filepath}")

if __name__ == "__main__":
    print(f"Generating fallback clips into {OUTPUT_DIR}")
    for token in ALL_TOKENS:
        create_clip(token)
    print("Done generating clips.")
