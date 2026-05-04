import cv2
import sys
import time

def run_diagnostic():
    print("--- Bamah's Sign Language AI: CAMERA DIAGNOSTIC ---")
    print("This tool checks if your MacBook can actually see any cameras.")
    
    found_any = False
    for i in range(4):
        print(f"\n[Index {i}] Probing...")
        # Try both backends
        for backend in [cv2.CAP_AVFOUNDATION, cv2.CAP_ANY]:
            backend_name = "AVFOUNDATION" if backend == cv2.CAP_AVFOUNDATION else "NATIVE"
            cap = cv2.VideoCapture(i, backend)
            
            if cap.isOpened():
                ret, frame = cap.read()
                if ret:
                    h, w = frame.shape[:2]
                    print(f"✅ SUCCESS on Index {i} ({backend_name})!")
                    print(f"   Resolution: {w}x{h}")
                    print("   Closing in 2 seconds...")
                    cap.release()
                    found_any = True
                    break
                else:
                    print(f"   ⚠️ Index {i} ({backend_name}) opened but gave NO IMAGE.")
                cap.release()
            else:
                print(f"   ❌ Index {i} ({backend_name}) not accessible.")
                
    if not found_any:
        print("\n--- CRITICAL: No Cameras Found ---")
        print("1. Your MacBook is blocking ALL camera access for this Terminal.")
        print("2. Go to System Settings -> Privacy & Security -> Camera.")
        print("3. FIND 'TERMINAL' (and VS Code) and ENABLE THEM.")
    else:
        print("\n✅ Hardware is visible. The app should now be able to connect.")

if __name__ == "__main__":
    run_diagnostic()
