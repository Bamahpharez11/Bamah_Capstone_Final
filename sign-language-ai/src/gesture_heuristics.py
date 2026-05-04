import numpy as np

class GestureHeuristics:
    def __init__(self):
        # Finger Tips: 4 (Thumb), 8 (Index), 12 (Middle), 16 (Ring), 20 (Pinky)
        # Finger PIP/DIP: 2/3, 6/7, 10/11, 14/15, 18/19
        self.tips = [8, 12, 16, 20]
        self.pips = [6, 10, 14, 18]

    def get_finger_states(self, landmarks):
        """Returns True if finger is extended."""
        states = []
        for tip, pip in zip(self.tips, self.pips):
            # In image coords, smaller y is "up"
            if landmarks[tip].y < landmarks[pip].y:
                states.append(True)
            else:
                states.append(False)
        
        # Thumb: check if tip is sufficiently far from pinky-base (17)
        thumb_ext = np.sqrt((landmarks[4].x - landmarks[17].x)**2 + (landmarks[4].y - landmarks[17].y)**2) > 0.15
        states.insert(0, thumb_ext)
        return states

    def recognize(self, landmarks):
        if not landmarks: return None
        
        # 1. Get States (T, I, M, R, P)
        states = self.get_finger_states(landmarks)
        t, i, m, r, p = states
        
        # 2. YES: Fist (All folded)
        if not i and not m and not r and not p:
            return "YES"
            
        # 3. NO: Index + Middle touch Thumb (Snapping/Pinch)
        dist_i = np.sqrt((landmarks[4].x - landmarks[8].x)**2 + (landmarks[4].y - landmarks[8].y)**2)
        dist_m = np.sqrt((landmarks[4].x - landmarks[12].x)**2 + (landmarks[4].y - landmarks[12].y)**2)
        if dist_i < 0.05 and dist_m < 0.05 and not r and not p:
            return "NO"
            
        # 4. YOU: Index Pointing forward
        if i and not m and not r and not p and not t:
            return "YOU"
            
        # 5. ME: Index Pointing back/slanted
        if i and not m and not r and not p and landmarks[8].z > landmarks[6].z: # Pointing toward camera/chest
            return "ME"

        # 6. WATER: 'W' shape
        if i and m and r and not p:
            return "WATER"
            
        # 7. OK: Index and Thumb touch
        if dist_i < 0.05 and m and r and p:
            return "OK"
            
        # 8. FOOD/EAT: All fingers touch thumb tip
        dist_all = sum([np.sqrt((landmarks[4].x - landmarks[tip].x)**2 + (landmarks[4].y - landmarks[tip].y)**2) for tip in self.tips])
        if dist_all < 0.25:
            return "FOOD"

        # 9. HELLO / STOP / THANK YOU (Open Hand)
        if i and m and r and p:
            # HELLO: Straight up
            if abs(landmarks[0].x - landmarks[12].x) < 0.05:
                # Check for "HOW" movement (palms rotating toward chest)
                # For simplicity, if thumb is tucked and hand is moving up
                return "HELLO"
            # STOP: Flat palm (z-axis depth)
            if abs(landmarks[4].z - landmarks[20].z) < 0.02:
                return "STOP"
            # THANK YOU: Slanted forward
            return "THANK YOU"

        # 10. NUMBERS (1-5)
        if i and not m and not r and not p and not t:
            return "1"
        if i and m and not r and not p and not t:
            return "2"
        if t and i and m and not r and not p:
            return "3"
        if i and m and r and p and not t:
            return "4"
        if t and i and m and r and p:
            return "5"

        # 11. WHERE (Index shaking)
        if i and not m and not r and not p:
            # Check for horizontal variation over time? 
            # For a single frame, we'll just label it as "WHERE/POINTER"
            return "WHERE"

        # 12. GOOD / HOW (Thumb out, others curled)
        if not i and not m and not r and not p and t:
            # Check if thumb is pointing UP (y-coord of tip < pip)
            if landmarks[4].y < landmarks[3].y:
                return "GOOD"
            return "HOW"

        # 13. BAD / PINKY (Pinky extended, others curled)
        if p and not i and not m and not r and not t:
            return "BAD"

        # 14. PLEASE (Open flat hand near chest level - approximate)
        if i and m and r and p and t:
            # Check if hand is oriented "sideways" (palm in)
            return "PLEASE"

        # 15. SORRY (Fist near chest level - approximate)
        if not i and not m and not r and not p and not t:
            return "SORRY"

        return None

if __name__ == "__main__":
    pass
