import numpy as np

class AlphabetHeuristics:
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
        
        # Thumb is special (usually x-coord comparison)
        # Assuming right hand for now
        thumb_extended = landmarks[4].x > landmarks[3].x if landmarks[4].x > landmarks[17].x else landmarks[4].x < landmarks[3].x
        states.insert(0, thumb_extended)
        
        return states

    def classify(self, landmarks):
        if not landmarks: return None
        
        states = self.get_finger_states(landmarks)
        # T, I, M, R, P (Thumb, Index, Middle, Ring, Pinky)
        t, i, m, r, p = states
        
        # A: All folded, thumb on side
        if not i and not m and not r and not p:
            return "A"
        
        # B: All extended (flat hand)
        if i and m and r and p:
            return "B"
            
        # D: Index up, others closed
        if i and not m and not r and not p:
            return "D"
            
        # I: Pinky up, others closed
        if p and not i and not m and not r:
            return "I"
            
        # L: Thumb and Index up
        if t and i and not m and not r and not p:
            return "L"
            
        # V: Index and Middle up
        if i and m and not r and not p:
            return "V"
            
        # W: Index, Middle, Ring up
        if i and m and r and not p:
            return "W"
            
        # Y: Thumb and Pinky up
        if t and p and not i and not m and not r:
            return "Y"
            
        # C: Curved hand (approximate by distance)
        # (Skipping complex ones for prototype, but adding common ones)
        
        # U: Index and Middle up and touching
        if i and m and not r and not p:
            # Check distance between Index Tip (8) and Middle Tip (12)
            dist = np.sqrt((landmarks[8].x - landmarks[12].x)**2 + (landmarks[8].y - landmarks[12].y)**2)
            if dist < 0.05: return "U"
            else: return "V"
            
        # F: Index tip touching thumb, others up
        if not i and m and r and p:
            return "F"

        return "Searching..."

if __name__ == "__main__":
    # Test stub
    pass
