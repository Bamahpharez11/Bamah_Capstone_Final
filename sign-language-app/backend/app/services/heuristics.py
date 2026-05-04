import numpy as np

class SignHeuristics:
    def __init__(self):
        # Finger Tips: 4 (Thumb), 8 (Index), 12 (Middle), 16 (Ring), 20 (Pinky)
        # Finger PIP/DIP: 2/3, 6/7, 10/11, 14/15, 18/19
        self.tips = [8, 12, 16, 20]
        self.pip = [6, 10, 14, 18]

    def get_finger_states(self, landmarks):
        """
        landmarks: list of (x,y,z) objects from MediaPipe
        Returns: list of booleans [Index, Middle, Ring, Pinky] (True if extended)
        """
        states = []
        # Index to Pinky
        for tip, pip in zip(self.tips, self.pip):
            # In image coords, smaller y is "up"
            if landmarks[tip].y < landmarks[pip].y:
                states.append(True)
            else:
                states.append(False)
        
        # Thumb is special
        # For simplicity, check if thumb tip is far enough from index base
        thumb_extended = np.sqrt((landmarks[4].x - landmarks[5].x)**2 + (landmarks[4].y - landmarks[5].y)**2) > 0.05
        states.insert(0, thumb_extended)
        
        return states

    def classify_alphabet(self, landmarks):
        if not landmarks: return None
        states = self.get_finger_states(landmarks)
        t, i, m, r, p = states
        
        if not i and not m and not r and not p: return "A"
        if i and m and r and p: return "B"
        if i and not m and not r and not p: return "D"
        if p and not i and not m and not r: return "I"
        if t and i and not m and not r and not p: return "L"
        if i and m and not r and not p: return "V"
        if i and m and r and not p: return "W"
        if t and p and not i and not m and not r: return "Y"
        if not i and m and r and p: return "F"
        return None

    def classify_gesture(self, landmarks):
        if not landmarks: return None
        states = self.get_finger_states(landmarks)
        t, i, m, r, p = states
        
        # YES: Fist (All folded)
        if not i and not m and not r and not p:
            return "YES"
            
        # NO: Index + Middle touch Thumb
        dist_i = np.sqrt((landmarks[4].x - landmarks[8].x)**2 + (landmarks[4].y - landmarks[8].y)**2)
        dist_m = np.sqrt((landmarks[4].x - landmarks[12].x)**2 + (landmarks[4].y - landmarks[12].y)**2)
        if dist_i < 0.05 and dist_m < 0.05:
            return "NO"
            
        # YOU: Index Pointing forward
        if i and not m and not r and not p:
            return "YOU"
            
        # WATER: 'W' shape (same as alphabetic W)
        if i and m and r and not p:
            return "WATER"
            
        # OK: Index and Thumb touch
        if dist_i < 0.05 and m and r and p:
            return "OK"
            
        # HELLO: Open Hand
        if i and m and r and p and t:
            return "HELLO"

        return None
