import sys
import os

# Add src to path
sys.path.append(os.path.join(os.path.dirname(__file__), 'src'))

try:
    from app import SignLanguageApp
except ImportError as e:
    print(f"Error importing app: {e}")
    print("Make sure you have installed requirements: pip install -r requirements.txt")
    sys.exit(1)

if __name__ == "__main__":
    app = SignLanguageApp()
    app.protocol("WM_DELETE_WINDOW", app.on_close)
    app.mainloop()
