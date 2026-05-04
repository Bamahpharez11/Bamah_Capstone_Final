import cv2
import numpy as np
import os
import csv
import time
from hand_tracker import HandTracker

DATA_DIR = os.path.join(os.path.dirname(__file__), '..', 'data')
os.makedirs(DATA_DIR, exist_ok=True)

class DataCollector:
    def __init__(self, camera_index=0):
        self.tracker = HandTracker(num_hands=1)
        self.sequence_length = 30
        self.data_dir = os.path.join(DATA_DIR, 'sequences')
        self.camera_index = camera_index
        os.makedirs(self.data_dir, exist_ok=True)

    def record_sign(self, label, num_sequences=30):
        label_dir = os.path.join(self.data_dir, label)
        os.makedirs(label_dir, exist_ok=True)
        
        print(f"Preparing to record sign: '{label}'")
        print("Sequence length: 30 frames (~1 sec)")
        print("Get ready... 3")
        time.sleep(1)
        print("2")
        time.sleep(1)
        print("1")
        time.sleep(1)
        print("GO!")

        cap = cv2.VideoCapture(self.camera_index)
        sequence_count = 0
        
        while sequence_count < num_sequences:
            sequence = []
            frame_count = 0
            
            # Record one 30-frame sequence
            while frame_count < self.sequence_length:
                success, img = cap.read()
                if not success: continue

                result = self.tracker.find_hands(img)
                img = self.tracker.draw_landmarks(img, result)
                lms = self.tracker.get_normalized_landmarks(result, hand_index=0)
                
                if lms:
                    sequence.append(lms)
                    frame_count += 1
                    status_color = (0, 255, 0)
                else:
                    status_color = (0, 0, 255)
                
                cv2.putText(img, f"Seq: {sequence_count+1}/{num_sequences} | Frame: {frame_count}/30", 
                           (50, 50), cv2.FONT_HERSHEY_SIMPLEX, 1, status_color, 2)
                cv2.imshow("Data Collector", img)
                if cv2.waitKey(1) & 0xFF == ord('q'): return

            # Save the full sequence
            file_path = os.path.join(label_dir, f"{int(time.time() * 1000)}.npy")
            np.save(file_path, np.array(sequence))
            sequence_count += 1
            print(f"Captured sequence {sequence_count}/{num_sequences}")
            time.sleep(0.5) # Short break between sequences
        
        cap.release()
        cv2.destroyAllWindows()
        print(f"Finished recording sequences for '{label}'.")

if __name__ == "__main__":
    import argparse
    parser = argparse.ArgumentParser()
    parser.add_argument("label", help="The name of the sign to record")
    parser.add_argument("--samples", type=int, default=50, help="Number of samples to collect")
    args = parser.parse_args()
    
    collector = DataCollector()
    collector.record_sign(args.label, args.samples)
