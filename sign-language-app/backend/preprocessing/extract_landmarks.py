import os
import cv2
import mediapipe as mp
import numpy as np

mp_holistic = mp.solutions.holistic

def extract_landmarks_from_video(video_path, output_npy_path):
    """
    Processes a video with MediaPipe Holistic and outputs a sequence of landmarks.
    Expected output shape: (frames, 225)
    Since WLASL or MS-ASL videos can be short, we process all frames.
    """
    cap = cv2.VideoCapture(video_path)
    sequence = []

    with mp_holistic.Holistic(min_detection_confidence=0.5, min_tracking_confidence=0.5) as holistic:
        while cap.isOpened():
            ret, frame = cap.read()
            if not ret:
                break

            # Convert BGR to RGB
            image = cv2.cvtColor(frame, cv2.COLOR_BGR2RGB)
            image.flags.writeable = False

            results = holistic.process(image)

            # Flatten pose and hands into one array
            pose = np.array([[res.x, res.y, res.z, res.visibility] for res in results.pose_landmarks.landmark]).flatten() if results.pose_landmarks else np.zeros(33 * 4)
            lh = np.array([[res.x, res.y, res.z] for res in results.left_hand_landmarks.landmark]).flatten() if results.left_hand_landmarks else np.zeros(21 * 3)
            rh = np.array([[res.x, res.y, res.z] for res in results.right_hand_landmarks.landmark]).flatten() if results.right_hand_landmarks else np.zeros(21 * 3)

            # 33*4 + 21*3 + 21*3 = 132 + 63 + 63 = 258 features
            # Or MVP: extract just x,y,z -> 33*3 + 42*3 = 99 + 126 = 225
            
            frame_features = np.concatenate([
                np.array([[r.x, r.y, r.z] for r in results.pose_landmarks.landmark]).flatten() if results.pose_landmarks else np.zeros(33*3),
                lh,
                rh
            ])
            sequence.append(frame_features)
            
    cap.release()
    np.save(output_npy_path, np.array(sequence))
    print(f"Saved {len(sequence)} frames to {output_npy_path}")

if __name__ == "__main__":
    print("Run this script iteratively over WLASL/MS-ASL dataset videos.")
    # extract_landmarks_from_video('path/to/video.mp4', 'path/to/vid.npy')
