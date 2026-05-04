import mediapipe as mp
try:
    from mediapipe.tasks import python
    from mediapipe.tasks.python import vision
    print("MediaPipe Tasks API found!")
    print(vision.HandLandmarker)
except ImportError as e:
    print(f"Import failed: {e}")
except AttributeError as e:
    print(f"Attribute error: {e}")
