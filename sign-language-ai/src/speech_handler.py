import speech_recognition as sr
import threading

class SpeechHandler:
    def __init__(self):
        self.recognizer = sr.Recognizer()
        self.recognizer.energy_threshold = 300
        self.recognizer.dynamic_energy_threshold = True
        self.recognizer.pause_threshold = 0.8
        self.microphone = self._find_best_microphone()
        self.is_listening = False

    def _find_best_microphone(self):
        try:
            mics = sr.Microphone.list_microphone_names()
            print("--- Detected Microphones ---")
            best_index = None
            for i, name in enumerate(mics):
                print(f" {i}: {name}")
                if "MacBook Pro Microphone" in name:
                    best_index = i
            print("------------------------------")
            
            if best_index is not None:
                print(f"Selected: {mics[best_index]}")
                return sr.Microphone(device_index=best_index)
            else:
                print("Using default microphone")
                return sr.Microphone()
        except Exception as e:
            print(f"Error selecting microphone: {e}")
            return sr.Microphone()

    def listen_and_recognize(self, callback):
        """
        Listens for English audio and calls callback with recognized text.
        Explicitly uses en-US locale for accurate English speech recognition.
        Runs in a separate thread to avoid blocking UI.
        """
        def _listen():
            self.is_listening = True
            try:
                # 1. Quick Internet Check
                import socket
                try:
                    socket.create_connection(("www.google.com", 80), timeout=2)
                    print("DEBUG: Internet connection OK.")
                except Exception:
                    print("ERROR: No internet connection. Google Speech Recognition will fail.")
                    callback(None, "Internet connection error - check your WiFi")
                    return

                with self.microphone as source:
                    print("DEBUG: Mic Stream Opening... (Waiting 1s for warm-up)")
                    import time
                    time.sleep(1.0) # Warm up for macOS CoreAudio
                    
                    print(f"DEBUG: Mic Active. Adjusting for noise (Current: {self.recognizer.energy_threshold})...")
                    self.recognizer.adjust_for_ambient_noise(source, duration=1.5)
                    print(f"DEBUG: New Energy Threshold: {self.recognizer.energy_threshold}")
                    
                    if self.recognizer.energy_threshold > 3000:
                        print("WARNING: Background noise is too high. Speech might not detect.")
                    
                    print("USER ACTION: Speak clearly into the microphone now...")
                    audio = self.recognizer.listen(source, timeout=10, phrase_time_limit=12)
                    print("DEBUG: Audio chunk captured. Sending for processing...")

                print("Recognition in progress (Google/en-US)...")
                text = self.recognizer.recognize_google(audio, language="en-US")
                print(f"RESULT: {text}")
                callback(text)
            except sr.WaitTimeoutError:
                print("DEBUG: Listening timed out (No audio detected).")
                callback(None, "No speech detected - Please check your mic and speak louder")
            except sr.UnknownValueError:
                print("DEBUG: Google could not interpret the audio.")
                callback(None, "Could not understand - please speak clearly in English")
            except sr.RequestError as e:
                print(f"Speech recognition service error: {e}")
                callback(None, f"Service error (check internet): {e}")
            except Exception as e:
                print(f"Speech error: {e}")
                callback(None, str(e))
            finally:
                self.is_listening = False

        threading.Thread(target=_listen, daemon=True).start()


if __name__ == "__main__":
    # Test
    def test_callback(text, error=None):
        if text:
            print(f"Test Success: {text}")
        else:
            print(f"Test Error: {error}")

    handler = SpeechHandler()
    handler.listen_and_recognize(test_callback)
    import time
    time.sleep(10)
