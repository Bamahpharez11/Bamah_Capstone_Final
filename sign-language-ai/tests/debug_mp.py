import mediapipe as mp
print(f"File: {mp.__file__}")
try:
    print(f"Solutions: {mp.solutions}")
except AttributeError:
    print("No solutions attribute")
print(f"Dir: {dir(mp)}")
