import sys
import os
sys.path.append(os.path.join(os.path.dirname(__file__), '..', 'src'))

import cv2
from hand_tracker import HandTracker
import time

def main():
    # Make sure we are at root for model path finding
    os.chdir(os.path.join(os.path.dirname(__file__), '..'))
    
    print(f"Loading HandTracker... CWD: {os.getcwd()}")
    try:
        detector = HandTracker()
    except Exception as e:
        print(f"Failed to initialize HandTracker: {e}")
        return

    cap = cv2.VideoCapture(0)
    if not cap.isOpened():
        print("Error: Could not open camera.")
        return

    print("Starting Hand Tracking Test (Tasks API)... Press 'q' to quit.")
    
    p_time = 0
    
    while True:
        success, img = cap.read()
        if not success:
            print("Failed to read frame")
            break

        # Send frame to detector
        # returns latest available result from background thread
        result = detector.find_hands(img)
        
        # Draw on current frame using latest result
        img = detector.draw_landmarks(img, result)
        
        # Get data
        lm_list = detector.get_landmarks_list(img.shape, result)
        if len(lm_list) != 0:
            # Print occasionally to not spam
            # print(f"Index Tip: {lm_list[8]}")
            pass

        c_time = time.time()
        fps = 1 / (c_time - p_time) if c_time > p_time else 0
        p_time = c_time

        cv2.putText(img, f'FPS: {int(fps)}', (10, 70), cv2.FONT_HERSHEY_PLAIN, 3, (255, 0, 255), 3)

        cv2.imshow("Hand Tracking Test", img)
        if cv2.waitKey(1) & 0xFF == ord('q'):
            break

    detector.landmarker.close() 
    cap.release()
    cv2.destroyAllWindows()

if __name__ == "__main__":
    main()
