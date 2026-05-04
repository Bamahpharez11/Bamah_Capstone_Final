import cv2
import mediapipe as mp
import numpy as np
import time
import os

from mediapipe.tasks import python
from mediapipe.tasks.python import vision

class HandTracker:
    def __init__(self, model_path='models/hand_landmarker.task', num_hands=2, min_conf=0.5):
        self.model_path = model_path
        
        if not os.path.exists(self.model_path):
            # Fallback path if run from different dir
            alt_path = os.path.join(os.path.dirname(__file__), '..', self.model_path)
            if os.path.exists(alt_path):
                self.model_path = alt_path

        # Create HandLandmarker options
        base_options = python.BaseOptions(model_asset_path=self.model_path)
        options = vision.HandLandmarkerOptions(
            base_options=base_options,
            running_mode=vision.RunningMode.IMAGE,
            num_hands=num_hands,
            min_hand_detection_confidence=min_conf,
            min_hand_presence_confidence=min_conf,
            min_tracking_confidence=min_conf
        )
        
        self.landmarker = vision.HandLandmarker.create_from_options(options)

    def find_hands(self, img):
        """
        Sends frame to MediaPipe (synchronous IMAGE mode for stability).
        """
        # Convert to MediaPipe Image
        mp_image = mp.Image(image_format=mp.ImageFormat.SRGB, data=cv2.cvtColor(img, cv2.COLOR_BGR2RGB))
        
        # Detect synchronously
        result = self.landmarker.detect(mp_image)
        return result

    def draw_landmarks(self, img, result):
        """
        Draws landmarks on the image.
        """
        if not result or not result.hand_landmarks:
            return img

        # Drawing utility helper (manual implementation since mp.solutions.drawing_utils might be missing)
        # We can try to use solutions.drawing_utils if we can find it, but assuming it's missing:
        h, w, c = img.shape
        
        # Pulse effect based on time
        pulse = int(2 * np.sin(time.time() * 5)) # -2 to 2
        
        for hand_landmarks in result.hand_landmarks:
            connections = [
                (0,1), (1,2), (2,3), (3,4), # Thumb
                (0,5), (5,6), (6,7), (7,8), # Index
                (5,9), (9,10), (10,11), (11,12), # Middle
                (9,13), (13,14), (14,15), (15,16), # Ring
                (13,17), (17,18), (18,19), (19,20), # Pinky
                (0,17) # Wrist to Pinky Base
            ]
            
            # Pre-calculate coordinates
            coords = []
            for lm in hand_landmarks:
                coords.append((int(lm.x * w), int(lm.y * h)))
                
            # 1. Draw "Glow" Connections (Thicker, dark cyan)
            for s, e in connections:
                cv2.line(img, coords[s], coords[e], (150, 150, 0), 4) # Darker Cyan glow
            
            # 2. Draw Main Connections (Bright Cyan)
            for s, e in connections:
                cv2.line(img, coords[s], coords[e], (255, 255, 50), 2) # Bright Cyan
                
            # 3. Draw Landmarks (Neon Gold with Pulse)
            for i, coord in enumerate(coords):
                radius = 4 + pulse if i in [4, 8, 12, 16, 20] else 3 # Tips pulse more
                # Outer glow
                cv2.circle(img, coord, radius + 2, (0, 150, 200), -1) 
                # Core
                cv2.circle(img, coord, radius, (0, 215, 255), -1) # Gold
                
        return img
                
        return img

    def get_landmarks_list(self, img_shape, result, hand_index=0):
        """
        Returns list of [id, x, y]
        """
        if not result or not result.hand_landmarks:
            return []
            
        if hand_index >= len(result.hand_landmarks):
            return []
            
        hand_lms = result.hand_landmarks[hand_index]
        h, w = img_shape[0], img_shape[1]
        
        lm_list = []
        for id, lm in enumerate(hand_lms):
            cx, cy = int(lm.x * w), int(lm.y * h)
            lm_list.append([id, cx, cy])
            
        return lm_list

    def get_normalized_landmarks(self, result, hand_index=0):
        """
        Returns flattened x,y,z list relative to wrist.
        """
        if not result or not result.hand_landmarks:
            return []
            
        if hand_index >= len(result.hand_landmarks):
            return []

        hand_lms = result.hand_landmarks[hand_index]
        normalized_lms = []
        
        # Wrist is index 0
        base_x, base_y, base_z = hand_lms[0].x, hand_lms[0].y, hand_lms[0].z
        
        for lm in hand_lms:
            normalized_lms.extend([lm.x - base_x, lm.y - base_y, lm.z - base_z])
            
        return normalized_lms
