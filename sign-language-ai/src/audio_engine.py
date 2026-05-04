import pyttsx3
import threading

class AudioEngine:
    def __init__(self):
        try:
            self.engine = pyttsx3.init()
            # Set properties
            self.engine.setProperty('rate', 150)    # Speed percent
            self.engine.setProperty('volume', 0.9)  # 0-1
        except Exception as e:
            print(f"Error initializing TTS engine: {e}")
            self.engine = None

    def speak(self, text):
        if not self.engine:
            return
        
        def _speak():
            try:
                self.engine.say(text)
                self.engine.runAndWait()
            except Exception as e:
                print(f"TTS Error: {e}")

        threading.Thread(target=_speak, daemon=True).start()

if __name__ == "__main__":
    ae = AudioEngine()
    ae.speak("Ghana Sign Language AI is ready.")
