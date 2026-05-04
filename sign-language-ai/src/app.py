import tkinter as tk
import customtkinter as ctk
import cv2
from PIL import Image, ImageTk
import threading
import time
import os
import numpy as np
from collections import deque
import queue

from hand_tracker import HandTracker
from classifier import SignClassifier
from temporal_classifier import TemporalSignClassifier
from linguistic_engine import LinguisticEngine
from alphabet_heuristics import AlphabetHeuristics
from gesture_heuristics import GestureHeuristics
from temporal_classifier import TemporalSignClassifier
from linguistic_engine import LinguisticEngine
from data_collector import DataCollector
from translator_engine import TranslatorEngine
from speech_handler import SpeechHandler
from audio_engine import AudioEngine

ctk.set_appearance_mode("Dark")
ctk.set_default_color_theme("blue")

class VisionWorker(threading.Thread):
    """
    Handles Camera capture, Hand tracking, and Classification in a separate thread
    to keep the UI responsive.
    """
    def __init__(self, app_ref, camera_index):
        super().__init__(daemon=True)
        self.app = app_ref
        self.camera_index = camera_index
        self.stopped = False
        self.result_queue = queue.Queue(maxsize=2)
        
    def stop(self):
        self.stopped = True

    def run(self):
        # 1. Try provided index, fallback to auto-scan if needed
        indices_to_try = [self.camera_index, 0, 1, 2]
        cap = None
        found_idx = -1
        
        for idx in indices_to_try:
            temp_cap = cv2.VideoCapture(idx, cv2.CAP_AVFOUNDATION)
            if temp_cap and temp_cap.isOpened():
                ret, _ = temp_cap.read()
                if ret:
                    cap = temp_cap
                    found_idx = idx
                    break
                else:
                    temp_cap.release()
            else:
                if temp_cap: temp_cap.release()

        if not cap:
            print("VisionWorker: No working camera found.")
            return

        # Update app's knowledge of which camera actually worked
        self.camera_index = found_idx
        self.app.camera_index = found_idx
        
        cap.set(cv2.CAP_PROP_FRAME_WIDTH, 640)
        cap.set(cv2.CAP_PROP_FRAME_HEIGHT, 480)
        
        while not self.stopped:
            ret, frame = cap.read()
            if not ret:
                break

            processing_results = {"frame": frame, "prediction": "Uninitialized", "confidence": 0, "landmarks": None}
            
            # Process with HandTracker if available
            if self.app.tracker:
                result = self.app.tracker.find_hands(frame)
                frame = self.app.tracker.draw_landmarks(frame, result)
                processing_results["frame"] = frame

                if result and result.hand_landmarks:
                    lms = self.app.tracker.get_normalized_landmarks(result, 0)
                    processing_results["landmarks"] = lms
                    
                    # 1. Run Classification
                    pred = "Uninitialized"
                    conf = 0
                    
                    if self.app.is_spelling_mode:
                        char_pred = self.app.alphabet_engine.classify(result.hand_landmarks[0])
                        pred, conf = char_pred, 0.9
                    else:
                        # LSTM vs RFC
                        if len(self.app.sequence_buffer) >= 29: # We need 30
                            seq = np.array(self.app.sequence_buffer + [lms])
                            pred, conf = self.app.temporal_classifier.predict(seq)
                        else:
                            pred, conf = self.app.classifier.predict(lms)
                    
                    processing_results["prediction"] = pred
                    processing_results["confidence"] = conf
            
            # Put in queue (non-blocking drop if full)
            try:
                if self.result_queue.full():
                    self.result_queue.get_nowait()
                self.result_queue.put_nowait(processing_results)
            except:
                pass
                
        cap.release()

class SignLanguageApp(ctk.CTk):
    def __init__(self):
        super().__init__()

        self.title("Bamah's Sign Language AI")
        self.geometry("1100x700")

        # UI SETUP ONLY (Make it open FAST)
        self.status_label = ctk.CTkLabel(self, text="⚡ STARTING BAMAH'S AI...", font=ctk.CTkFont(size=12))
        self.status_label.grid(row=1, column=0, columnspan=2, sticky="ew", padx=20, pady=(0, 10))
        
        # Placeholder for hardware/models
        self.cap = None
        self.tracker = None
        self.classifier = None
        self.temporal_classifier = None
        self.linguistic_engine = None
        self.alphabet_engine = None
        self.gesture_engine = None
        self.translator = None
        self.speech_handler = None
        self.audio_engine = None
        self.data_collector_ref = None 
        self.vision_worker = None
        self.vision_queue = None

        # Sentence Building State
        self.current_sentence = []
        self.sequence_buffer = []  # Sliding window for LSTM (30 frames)
        self.last_predicted_sign = None
        self.stable_frames_count = 0
        self.STABILITY_THRESHOLD = 5 # Reduced for LSTM which has its own temporal context
        self.last_activity_time = time.time()

        self.voice_subtitles = []          # History of spoken phrases
        self.is_continuous_listening = False  # Continuous mic mode toggle
        self.is_spelling_mode = False      # A-Z Fingerspelling mode
        self.spelling_last_char = None
        self.spelling_frames_count = 0
        self.subtitle_clear_job = None     # Timer for auto-clearing the gold bar
        self.prediction_history = deque(maxlen=10) # For smoothing
        self.confidence_history = deque(maxlen=10)

        # Layout
        self.grid_columnconfigure(1, weight=1)
        self.grid_rowconfigure(0, weight=1)
        self.grid_rowconfigure(1, weight=0)

        # Sidebar
        self.sidebar = ctk.CTkFrame(self, width=160, corner_radius=0)
        self.sidebar.grid(row=0, column=0, sticky="nsew")
        self.sidebar.grid_rowconfigure(5, weight=1)

        self.logo_label = ctk.CTkLabel(self.sidebar, text="Bamah's AI", font=ctk.CTkFont(size=20, weight="bold"))
        self.logo_label.grid(row=0, column=0, padx=20, pady=(20, 10))

        self.btn_sign_to_text = ctk.CTkButton(self.sidebar, text="🤟 Sign to Text", command=self.show_sign_to_text_view, fg_color="#10D8FF", hover_color="#00A8CF", text_color="black")
        self.btn_sign_to_text.grid(row=1, column=0, padx=20, pady=10)

        self.btn_translate = ctk.CTkButton(self.sidebar, text="Conversation Mode", command=self.show_translation_view)
        self.btn_translate.grid(row=2, column=0, padx=20, pady=10)

        self.btn_voice = ctk.CTkButton(
            self.sidebar,
            text="🎤 Voice Mode",
            command=self.show_voice_view,
            fg_color="#1a6a1a",
            hover_color="#145214"
        )
        self.btn_voice.grid(row=3, column=0, padx=20, pady=10)

        self.btn_teach = ctk.CTkButton(self.sidebar, text="Teach Mode", command=self.show_teach_view)
        self.btn_teach.grid(row=4, column=0, padx=20, pady=10)

        self.btn_dictionary = ctk.CTkButton(
            self.sidebar, 
            text="📖 AI Dictionary", 
            command=self.show_dictionary_view,
            fg_color="#a8329e",
            hover_color="#8a2a82"
        )
        self.btn_dictionary.grid(row=5, column=0, padx=20, pady=10)

        self.btn_reset_cam = ctk.CTkButton(
            self.sidebar, 
            text="🔄 Restart Camera", 
            command=self.force_restart_camera,
            fg_color="#a16a1a",
            hover_color="#845214"
        )
        self.btn_reset_cam.grid(row=6, column=0, padx=20, pady=10)

        self.cam_select = ctk.CTkOptionMenu(
            self.sidebar,
            values=["Index 0", "Index 1"],
            command=self.change_camera
        )
        self.cam_select.grid(row=6, column=0, padx=20, pady=10)
        self.cam_select.set("Change Camera")

        # Main Content Area
        self.main_frame = ctk.CTkFrame(self, corner_radius=0, fg_color="transparent")
        self.main_frame.grid(row=0, column=1, sticky="nsew", padx=20, pady=20)
        
        # Global Status Bar (Moved up for early feedback)
        # self.status_label = ctk.CTkLabel(self, text="Ready", font=ctk.CTkFont(size=12))
        # self.status_label.grid(row=1, column=0, columnspan=2, sticky="ew", padx=20, pady=(0, 10))
        
        self.camera_list = []
        self.is_camera_running = False
        self.camera_index = 1 # Laptop's Real FaceTime Camera (Skipping Ghost Index 0)
        self.is_playing_sign = False
        self.current_view = None

        self.show_sign_to_text_view() # Default view
        
        # PROMOTED START (No more delays, just find the camera)
        self.init_backend_components()
        self.start_camera()

    def init_backend_components(self):
        """Pre-loads AI models."""
        try:
            self.status_label.configure(text="🧠 BRAIN INITIALIZING...", text_color="orange")
            self.classifier = SignClassifier()
            self.temporal_classifier = TemporalSignClassifier()
            self.linguistic_engine = LinguisticEngine()
            self.alphabet_engine = AlphabetHeuristics()
            self.gesture_engine = GestureHeuristics()
            self.translator = TranslatorEngine()
            self.speech_handler = SpeechHandler()
            self.audio_engine = AudioEngine()
        except Exception:
            pass

    def lazy_load_ai(self):
        """Loads MediaPipe and AI models after the camera is established."""
        if self.tracker is None:
            self.status_label.configure(text="🧠 AI ENGINE ACTIVATED", text_color="orange")
            self.tracker = HandTracker()
            self.status_label.configure(text="✅ Sign AI Ready", text_color="green")

    def show_sign_to_text_view(self):
        self.clear_main_frame()
        self.current_view = "SignToText"
        
        self.main_frame.grid_columnconfigure(0, weight=1)
        self.main_frame.grid_rowconfigure(0, weight=1)

        # Large Camera Area
        self.cam_frame = ctk.CTkFrame(self.main_frame)
        self.cam_frame.grid(row=0, column=0, sticky="nsew", padx=10, pady=10)
        
        self.cam_label = ctk.CTkLabel(self.cam_frame, text="Camera Loading...")
        self.cam_label.pack(expand=True, fill="both", padx=10, pady=10)

        # Quick Swap Button
        self.btn_swap = ctk.CTkButton(
            self.cam_frame, 
            text="🔄 SWAP CAMERA (iPhone vs Laptop)", 
            command=self.swap_camera_cycle,
            fg_color="#a16a1a",
            hover_color="#845214",
            width=250
        )
        self.btn_swap.pack(pady=10)

        self.live_label = ctk.CTkLabel(self.cam_frame, text="Detecting: ...", font=ctk.CTkFont(size=22, weight="bold"))
        self.live_label.pack(pady=10)

        # Controls & Output Area
        self.bottom_frame = ctk.CTkFrame(self.main_frame)
        self.bottom_frame.grid(row=1, column=0, sticky="ew", padx=10, pady=(0, 10))
        
        self.prediction_label = ctk.CTkLabel(self.bottom_frame, text="AI Interpretation: ", font=ctk.CTkFont(size=36, weight="bold"), text_color="#10D8FF")
        self.prediction_label.pack(side="left", padx=20, pady=20)

        util_frame = ctk.CTkFrame(self.bottom_frame, fg_color="transparent")
        util_frame.pack(side="right", padx=20)

        self.btn_spelling = ctk.CTkButton(util_frame, text="🔤 ABCD Mode: OFF", command=self.toggle_spelling_mode, width=140)
        self.btn_spelling.pack(pady=5)
        
        self.btn_clear = ctk.CTkButton(util_frame, text="Clear Output", command=self.clear_sentence, fg_color="#FF4B4B", width=140)
        self.btn_clear.pack(pady=5)

        # Subtitle Bar (Persistent)
        self.subtitle_frame = ctk.CTkFrame(self.main_frame, height=80, fg_color="#0a0a1a")
        self.subtitle_frame.grid(row=2, column=0, sticky="ew", padx=10, pady=(0, 10))
        self.subtitle_frame.grid_propagate(False)

        self.subtitle_label = ctk.CTkLabel(
            self.subtitle_frame,
            text="Perform a sign to see the translation here...",
            font=ctk.CTkFont(size=28, weight="bold"),
            text_color="#FFD700",
            wraplength=900
        )
        self.subtitle_label.pack(expand=True, fill="both")

        self.detect_cameras() # Search for alternatives (iPhone/Laptop)
        self.start_camera()

    def show_translation_view(self):
        self.clear_main_frame()
        self.current_view = "Translation"
        
        # Grid layout for Translation: Left=Camera, Right=Chat/Video
        self.main_frame.grid_columnconfigure(0, weight=1)
        self.main_frame.grid_columnconfigure(1, weight=1)
        self.main_frame.grid_rowconfigure(0, weight=1)

        # Camera Frame (Left)
        self.cam_frame = ctk.CTkFrame(self.main_frame)
        self.cam_frame.grid(row=0, column=0, sticky="nsew", padx=10, pady=10)
        
        self.cam_label = ctk.CTkLabel(self.cam_frame, text="Camera Loading...")
        self.cam_label.pack(expand=True, fill="both", padx=10, pady=10)

        self.live_label = ctk.CTkLabel(self.cam_frame, text="Detecting: ...", font=ctk.CTkFont(size=18))
        self.live_label.pack(pady=5)

        # Transcript Frame (Right)
        self.chat_frame = ctk.CTkFrame(self.main_frame)
        self.chat_frame.grid(row=0, column=1, sticky="nsew", padx=10, pady=10)

        ctk.CTkLabel(self.chat_frame, text="Conversation Transcript", font=ctk.CTkFont(size=16, weight="bold")).pack(pady=(10, 0))
        
        self.chat_display = ctk.CTkTextbox(self.chat_frame, state="disabled", font=("Courier", 14))
        self.chat_display.pack(expand=True, fill="both", padx=10, pady=10)

        self.input_entry = ctk.CTkEntry(self.chat_frame, placeholder_text="Type to sign...")
        self.input_entry.pack(fill="x", padx=10, pady=(0, 10))
        self.input_entry.bind("<Return>", self.handle_text_input)

        self.btn_speak = ctk.CTkButton(self.chat_frame, text="🎤 Speak Once", command=self.start_listening)
        self.btn_speak.pack(fill="x", padx=10, pady=(0, 5))

        # Camera Selection Dropdown
        ctk.CTkLabel(self.chat_frame, text="Select Camera:", font=ctk.CTkFont(size=12)).pack(pady=(5,0))
        self.cam_select = ctk.CTkOptionMenu(
            self.chat_frame, 
            values=self.camera_list if self.camera_list else ["Camera 0"],
            command=self.change_camera
        )
        self.cam_select.set(f"Camera {self.camera_index}")
        self.cam_select.pack(fill="x", padx=10, pady=(0, 10))

        self.btn_continuous = ctk.CTkButton(
            self.chat_frame,
            text="🔴 Start Continuous Listen",
            command=self.toggle_continuous_listening,
            fg_color="#2a7a2a",
            hover_color="#1e5e1e"
        )
        self.btn_continuous.pack(fill="x", padx=10, pady=(0, 10))

        self.btn_spelling = ctk.CTkButton(
            self.chat_frame,
            text="🔤 ABCD Spelling: OFF",
            command=self.toggle_spelling_mode,
            fg_color="#555555",
            hover_color="#333333"
        )
        self.btn_spelling.pack(fill="x", padx=10, pady=(0, 10))

        self.bottom_frame = ctk.CTkFrame(self.main_frame)
        self.bottom_frame.grid(row=1, column=0, columnspan=2, sticky="ew", padx=10, pady=(0, 10))
        
        self.prediction_label = ctk.CTkLabel(self.bottom_frame, text="English Translation: ", font=ctk.CTkFont(size=32, weight="bold"), text_color="#10D8FF")
        self.prediction_label.pack(side="left", padx=20, pady=20)

        self.btn_clear = ctk.CTkButton(self.bottom_frame, text="Clear", width=80, command=self.clear_sentence, fg_color="#FF4B4B", hover_color="#D32F2F")
        self.btn_clear.pack(side="right", padx=20)

        # --- Voice Subtitle Bar ---
        self.subtitle_frame = ctk.CTkFrame(self.main_frame, height=60, fg_color="#0a0a1a")
        self.subtitle_frame.grid(row=2, column=0, columnspan=2, sticky="ew", padx=10, pady=(0, 10))
        self.subtitle_frame.grid_propagate(False)

        ctk.CTkLabel(self.subtitle_frame, text="🎤 Voice:", font=ctk.CTkFont(size=13), text_color="#888888").pack(side="left", padx=10)
        self.subtitle_label = ctk.CTkLabel(
            self.subtitle_frame,
            text="Sign or speak to see live subtitles here...",
            font=ctk.CTkFont(size=24, weight="bold"),
            text_color="#FFD700",
            wraplength=800,
            anchor="w"
        )
        self.subtitle_label.pack(side="left", padx=5, fill="x", expand=True)

        self.start_camera()

    def show_teach_view(self):
        self.clear_main_frame()
        self.current_view = "Teach"
        self.stop_camera() # Stop main loop, we might restart a different loop logic or reuse
        
        self.main_frame.grid_columnconfigure(0, weight=1)
        
        ctk.CTkLabel(self.main_frame, text="Teach New Signs", font=("Arial", 24)).pack(pady=20)
        
        self.lbl_sign_name = ctk.CTkEntry(self.main_frame, placeholder_text="Enter Sign Name (e.g. THANK YOU)")
        self.lbl_sign_name.pack(pady=10)
        
        # Camera Selection for Recording
        ctk.CTkLabel(self.main_frame, text="Use Camera:", font=ctk.CTkFont(size=12)).pack(pady=(5,0))
        self.teach_cam_select = ctk.CTkOptionMenu(
            self.main_frame, 
            values=self.camera_list if self.camera_list else ["Camera 0"],
            command=self.change_camera
        )
        self.teach_cam_select.set(f"Camera {self.camera_index}")
        self.teach_cam_select.pack(pady=(0, 20))
        
        button_row = ctk.CTkFrame(self.main_frame, fg_color="transparent")
        button_row.pack(pady=10)

        self.btn_record_static = ctk.CTkButton(button_row, text="📸 Record Pose (Static)", command=self.start_recording)
        self.btn_record_static.pack(side="left", padx=10)

        self.btn_record_gesture = ctk.CTkButton(button_row, text="🎬 Record Gesture (Sequence)", command=self.start_recording_sequence)
        self.btn_record_gesture.pack(side="left", padx=10)

        self.btn_retrain = ctk.CTkButton(self.main_frame, text="🧠 TRAIN TEMPORAL AI (LSTM)", command=self.retrain_temporal_model, fg_color="green", height=40)
        self.btn_retrain.pack(pady=20)
        
        self.status_label = ctk.CTkLabel(self.main_frame, text="Use 'Record Gesture' for high-standard temporal signs (ASL/GSL)")
        self.status_label.pack(pady=10)

        # Quick Start Section
        ctk.CTkLabel(self.main_frame, text="Quick Start Interactions:", font=ctk.CTkFont(size=14, weight="bold")).pack(pady=(20, 5))
        
        quick_frame = ctk.CTkFrame(self.main_frame, fg_color="transparent")
        quick_frame.pack(pady=5)

        interactions = ["HELLO", "ME", "YOU", "GO", "WANT", "STORE", "HELP", "WATER"]
        for interaction in interactions:
            btn = ctk.CTkButton(quick_frame, text=interaction, width=80, 
                               command=lambda i=interaction: self.quick_start_record_sequence(i),
                               fg_color="#3B8ED0", hover_color="#2B6DA0")
            btn.pack(side="left", padx=5)

    def quick_start_record(self, sign_name):
        self.lbl_sign_name.delete(0, 'end')
        self.lbl_sign_name.insert(0, sign_name)
        self.start_recording()

    def show_voice_view(self):
        self.clear_main_frame()
        self.stop_camera()
        self.is_continuous_listening = False
        self.current_view = "Voice"

        self.main_frame.grid_columnconfigure(0, weight=1)
        self.main_frame.grid_rowconfigure(0, weight=0)
        self.main_frame.grid_rowconfigure(1, weight=1)
        self.main_frame.grid_rowconfigure(2, weight=0)

        # Title
        ctk.CTkLabel(
            self.main_frame,
            text="🎤 Voice to Subtitles",
            font=ctk.CTkFont(size=26, weight="bold")
        ).pack(pady=(20, 5))

        ctk.CTkLabel(
            self.main_frame,
            text="Press the button below and speak — your words appear as subtitles",
            font=ctk.CTkFont(size=13),
            text_color="#888888"
        ).pack(pady=(0, 20))

        # Big microphone toggle button
        self.voice_mic_btn = ctk.CTkButton(
            self.main_frame,
            text="🎙  START LISTENING",
            font=ctk.CTkFont(size=20, weight="bold"),
            width=300,
            height=70,
            corner_radius=35,
            fg_color="#1a6a1a",
            hover_color="#145214",
            command=self.toggle_continuous_listening
        )
        self.voice_mic_btn.pack(pady=10)

        # Live subtitle display — big gold text box
        subtitle_outer = ctk.CTkFrame(self.main_frame, fg_color="#0d0d1f", corner_radius=12)
        subtitle_outer.pack(fill="x", padx=40, pady=(20, 10))

        ctk.CTkLabel(
            subtitle_outer,
            text="LIVE SUBTITLE",
            font=ctk.CTkFont(size=11),
            text_color="#444466"
        ).pack(anchor="w", padx=20, pady=(10, 0))

        self.voice_subtitle_display = ctk.CTkLabel(
            subtitle_outer,
            text="...",
            font=ctk.CTkFont(size=28, weight="bold"),
            text_color="#FFD700",
            wraplength=800,
            anchor="w",
            justify="left"
        )
        self.voice_subtitle_display.pack(fill="x", padx=20, pady=(5, 20))

        # Scrollable history of all heard phrases
        ctk.CTkLabel(
            self.main_frame,
            text="Phrase History",
            font=ctk.CTkFont(size=13, weight="bold"),
            text_color="#aaaaaa"
        ).pack(anchor="w", padx=40)

        self.voice_history_box = ctk.CTkTextbox(
            self.main_frame,
            font=ctk.CTkFont(size=14),
            state="disabled",
            height=160
        )
        self.voice_history_box.pack(fill="x", padx=40, pady=(5, 10))

        # Clear button
        ctk.CTkButton(
            self.main_frame,
            text="Clear History",
            width=140,
            fg_color="#555555",
            hover_color="#333333",
            command=self._clear_voice_history
        ).pack(pady=5)

    def _clear_voice_history(self):
        self.voice_subtitles.clear()
        self.voice_history_box.configure(state="normal")
        self.voice_history_box.delete("1.0", "end")
        self.voice_history_box.configure(state="disabled")
        self.voice_subtitle_display.configure(text="...")

    def show_dictionary_view(self):
        self.clear_main_frame()
        self.current_view = "Dictionary"
        self.stop_camera()
        
        self.main_frame.grid_columnconfigure(0, weight=1)
        self.main_frame.grid_rowconfigure(0, weight=0)
        self.main_frame.grid_rowconfigure(1, weight=1)

        # Title
        ctk.CTkLabel(self.main_frame, text="📖 Bamah's Sign Glossary", font=ctk.CTkFont(size=26, weight="bold")).pack(pady=20)

        # Scrollable Container for Cards
        scroll_frame = ctk.CTkScrollableFrame(self.main_frame, fg_color="transparent")
        scroll_frame.pack(fill="both", expand=True, padx=20, pady=10)

        # Sections
        sections = [
            {
                "title": "Essentials (YES, NO, WATER, HELP)",
                "image": "/Users/bamahp/.gemini/antigravity/brain/1b5429a9-9512-4076-80a7-d026c3b84e9c/sign_asl_yes_no_water_help_1775345288319.png",
                "desc": "Core interaction signs recognized by both AI and Heuristics."
            },
            {
                "title": "Actions (STOP, OK, ME, YOU, FOOD)",
                "image": "/Users/bamahp/.gemini/antigravity/brain/1b5429a9-9512-4076-80a7-d026c3b84e9c/sign_asl_stop_ok_me_you_food_1775345307588.png",
                "desc": "Conversational gestures and common nouns."
            },
            {
                "title": "Conversational (GOOD, BAD, PLEASE, SORRY)",
                "image": "/Users/bamahp/.gemini/antigravity/brain/1b5429a9-9512-4076-80a7-d026c3b84e9c/sign_asl_stop_ok_me_you_food_1775345307588.png",
                "desc": "Common social signs for daily interaction."
            },
            {
                "title": "Smart Questions (HOW, WHERE)",
                "image": "/Users/bamahp/.gemini/antigravity/brain/1b5429a9-9512-4076-80a7-d026c3b84e9c/sign_asl_stop_ok_me_you_food_1775345307588.png",
                "desc": "Combine these with 'YOU' to ask questions in natural English."
            },
            {
                "title": "Numbers (1-5)",
                "image": "/Users/bamahp/.gemini/antigravity/brain/1b5429a9-9512-4076-80a7-d026c3b84e9c/sign_asl_yes_no_water_help_1775345288319.png",
                "desc": "Hand-shape counting from 1 to 5."
            }
        ]

        for s in sections:
            section_frame = ctk.CTkFrame(scroll_frame, fg_color="#1a1a2e", corner_radius=15)
            section_frame.pack(fill="x", pady=15, padx=10)
            
            ctk.CTkLabel(section_frame, text=s["title"], font=ctk.CTkFont(size=18, weight="bold"), text_color="#10D8FF").pack(pady=(15, 5))
            ctk.CTkLabel(section_frame, text=s["desc"], font=ctk.CTkFont(size=13), text_color="#aaaaaa").pack(pady=(0, 10))
            
            if os.path.exists(s["image"]):
                img = Image.open(s["image"])
                # Resize for display while maintaining aspect ratio
                w, h = img.size
                target_w = 600
                target_h = int(h * (target_w / w))
                img = img.resize((target_w, target_h), Image.LANCZOS)
                
                img_tk = ImageTk.PhotoImage(img)
                lbl_img = ctk.CTkLabel(section_frame, image=img_tk, text="")
                lbl_img.image = img_tk # Keep reference
                lbl_img.pack(pady=10, padx=20)

        # Grammar Section
        grammar_frame = ctk.CTkFrame(scroll_frame, fg_color="#0d2a2a", corner_radius=15)
        grammar_frame.pack(fill="x", pady=15, padx=10)
        
        ctk.CTkLabel(grammar_frame, text="🧠 Smart Grammar Sequences", font=ctk.CTkFont(size=18, weight="bold"), text_color="#00FFCC").pack(pady=15)
        
        rules = [
            "ME + GO + STORE ➜ 'I am going to the store.'",
            "HOW + YOU ➜ 'How are you?'",
            "WHERE + YOU ➜ 'Where are you?'",
            "YOU + NAME + WHAT ➜ 'What is your name?'",
            "YOU + WANT + WATER ➜ 'Do you want some water?'"
        ]
        
        for rule in rules:
            ctk.CTkLabel(grammar_frame, text=rule, font=("Courier", 14), text_color="white").pack(pady=5)

    def clear_main_frame(self):
        for widget in self.main_frame.winfo_children():
            widget.destroy()
        # Clean up stale attribute references to avoid hasattr false positives
        attributes_to_clear = [
            'btn_speak', 'btn_continuous', 'subtitle_label', 'subtitle_frame', 
            'voice_subtitle_display', 'voice_history_box', 'voice_mic_btn', 
            'prediction_label', 'cam_label'
        ]
        for attr in attributes_to_clear:
            if hasattr(self, attr):
                delattr(self, attr)

    def detect_cameras(self):
        """Scans indices 0-4 to find available cameras."""
        self.camera_list = []
        for i in range(3): # Limit to 3 for faster startup
            try:
                cap = cv2.VideoCapture(i)
                if cap.isOpened():
                    self.camera_list.append(f"Camera {i}")
                    cap.release()
            except:
                continue
        if not self.camera_list:
            self.camera_list = ["Camera 0"]

    def change_camera(self, choice):
        """Callback for camera selection dropdown."""
        try:
            new_index = int(choice.split(" ")[1])
            if new_index != self.camera_index:
                self.camera_index = new_index
                self.stop_camera()
                self.start_camera()
        except:
            pass

    def force_restart_camera(self):
        """Hard reset of camera hardware."""
        self.stop_camera()
        self.detect_cameras()
        self.start_camera()

    def swap_camera_cycle(self):
        """Cycles to the next available camera index."""
        if not self.camera_list or len(self.camera_list) <= 1:
            self.detect_cameras() # Refresh
            
        if len(self.camera_list) > 1:
            current_choice_idx = self.camera_list.index(f"Camera {self.camera_index}")
            next_choice_idx = (current_choice_idx + 1) % len(self.camera_list)
            next_index = int(self.camera_list[next_choice_idx].split(" ")[1])
            self.camera_index = next_index
        else:
            # If still only 1, manually try the next logical index
            self.camera_index = 1 if self.camera_index == 0 else 0
            
    def start_camera(self):
        """Starts the VisionWorker thread for background processing."""
        if self.is_camera_running:
            return
            
        self.status_label.configure(text=f"📷 INITIALIZING STABLE VISION (Device {self.camera_index})...", text_color="orange")
        self.vision_worker = VisionWorker(self, self.camera_index)
        self.vision_queue = self.vision_worker.result_queue
        self.vision_worker.start()
        
        self.is_camera_running = True
        self.after(1000, self.lazy_load_ai)
        self.update_camera() # Start the UI consumption loop

    def stop_camera(self):
        self.is_camera_running = False
        if self.vision_worker:
            self.vision_worker.stop()
            self.vision_worker = None
        
        if hasattr(self, 'cam_label') and self.cam_label.winfo_exists():
            self.cam_label.configure(image="", text="Camera Stopped")

    def swap_camera_cycle(self):
        """Cycles to the next camera immediately."""
        self.is_camera_running = False
        if self.cap: self.cap.release()
        
        # Cycle 0 -> 1 -> 0
        next_idx = 1 if self.camera_index == 0 else 0
        self.camera_index = next_idx
        self.start_camera()

    def handle_camera_failure(self):
        if hasattr(self, 'status_label'):
            self.status_label.configure(text="❌ CAMERA ACCESS BLOCKED", text_color="red")
        
        error_msg = (
            "HARDWARE ACCESS DENIED\n\n"
            "1. macOS requires permission for Terminal/VS Code to use the camera.\n"
            "2. Go to System Settings -> Privacy & Security -> Camera.\n"
            "3. Ensure your Terminal or IDE is turned ON.\n"
            "4. Restart the app after granting permission."
        )
        
        if hasattr(self, 'cam_label') and self.cam_label.winfo_exists():
            self.cam_label.configure(text=error_msg, text_color="#FFBBBB")

    def stop_camera(self):
        self.is_camera_running = False
        if self.cap:
            self.cap.release()
            self.cap = None
        if hasattr(self, 'cam_label') and self.cam_label.winfo_exists():
            self.cam_label.configure(image="", text="Camera Stopped")

    def update_camera(self):
        if not self.is_camera_running or not self.vision_queue:
            return
        
        # Check if we should ignore updates (e.g. playing avatar)
        if self.is_playing_sign:
            self.after(10, self.update_camera)
            return

        try:
            # Drain the queue for the latest processed state
            data = None
            while not self.vision_queue.empty():
                data = self.vision_queue.get_nowait()
            
            if data:
                frame = data["frame"]
                pred = data["prediction"]
                conf = data["confidence"]
                lms = data["landmarks"]

                # 1. Update LSTM Buffer in main thread
                if lms is not None:
                    self.sequence_buffer.append(lms)
                    if len(self.sequence_buffer) > 30:
                        self.sequence_buffer.pop(0)

                # 2. UI Status Updates (Only if in correct view)
                if self.current_view in ["Translation", "SignToText"]:
                    if lms is not None:
                        # Smoothing & Stability logic
                        self.prediction_history.append(pred)
                        self.confidence_history.append(conf)
                        
                        if self.prediction_history.count(pred) > 7:
                            if pred != "Uncertain" and pred != "Uninitialized":
                                if pred == self.last_predicted_sign:
                                    self.stable_frames_count += 1
                                else:
                                    self.stable_frames_count = 0
                                    self.last_predicted_sign = pred
                                
                                if self.stable_frames_count >= self.STABILITY_THRESHOLD:
                                    if not self.current_sentence or self.current_sentence[-1] != pred:
                                        self.current_sentence.append(pred)
                                        self.last_activity_time = time.time()
                                        self.update_prediction_display()
                        
                        status_text = f"Detecting: {pred}" if pred != "Uncertain" else "Interpreting..."
                        if hasattr(self, 'live_label') and self.live_label.winfo_exists():
                            self.live_label.configure(text=status_text)
                    else:
                        self.stable_frames_count = 0
                        self.sequence_buffer = [] 
                        self.prediction_history.clear()
                        if hasattr(self, 'live_label') and self.live_label.winfo_exists():
                            self.live_label.configure(text="Waiting for hand...")

                    # Draw AI HUD overlays (on the processed frame)
                    pulse = abs(int(255 * np.sin(time.time() * 3)))
                    cv2.putText(frame, "● SENSING AI ACTIVE (STABLE)", (380, 30), 
                               cv2.FONT_HERSHEY_SIMPLEX, 0.5, (50, 255, pulse), 1)

                    # Update Label
                    frame_rgb = cv2.cvtColor(frame, cv2.COLOR_BGR2RGB)
                    img = Image.fromarray(frame_rgb)
                    imgtk = ImageTk.PhotoImage(image=img)
                    
                    if hasattr(self, 'cam_label') and self.cam_label.winfo_exists():
                        self.cam_label.configure(image=imgtk, text="")
                        self.cam_label.image = imgtk

        except queue.Empty:
            pass
        except Exception as e:
            print(f"Update Camera Error: {e}")

        # Continue loop
        self.after(20, self.update_camera)

    def handle_text_input(self, event):
        text = self.input_entry.get()
        if not text:
            return
            
        self.input_entry.delete(0, 'end')
        self.append_chat(f"You: {text}")
        
        # Get video sequence
        videos = self.translator.text_to_sign(text)
        if videos:
            self.append_chat(f"System: Playing translation...")
            threading.Thread(target=self.play_sign_sequence, args=(videos,), daemon=True).start()
        else:
            self.append_chat("System: No visual translation available.")

    def append_chat(self, msg):
        if hasattr(self, 'chat_display') and self.chat_display.winfo_exists():
            self.chat_display.configure(state="normal")
            self.chat_display.insert("end", msg + "\n")
            self.chat_display.see("end")
            self.chat_display.configure(state="disabled")
        else:
            # Fallback to printing to console if in a view without chat
            print(f"CHAT: {msg}")

    def start_recording(self):
        name = self.lbl_sign_name.get()
        if not name:
            self.status_label.configure(text="Please enter a name!", text_color="red")
            return
            
        # This blocks logic, might freeze UI unless threaded.
        # For prototype simplicity we invoke the CLI script logic or run in thread
        threading.Thread(target=self._recording_thread, args=(name,)).start()

    def start_recording_sequence(self):
        name = self.lbl_sign_name.get()
        if not name:
            self.status_label.configure(text="Please enter a name!", text_color="red")
            return
            
        def _seq_thread():
            if self.data_collector_ref is None:
                self.data_collector_ref = DataCollector(camera_index=self.camera_index)
            self.data_collector_ref.record_sign(name, num_sequences=30)
            self.after(0, lambda: self.status_label.configure(text=f"Sequences for '{name}' recorded!", text_color="green"))

        threading.Thread(target=_seq_thread, daemon=True).start()

    def quick_start_record_sequence(self, sign_name):
        self.lbl_sign_name.delete(0, 'end')
        self.lbl_sign_name.insert(0, sign_name)
        self.start_recording_sequence()

    def retrain_temporal_model(self):
        self.status_label.configure(text="Initialising LSTM Training... Check console for progress.", text_color="orange")
        def _train():
            success = self.temporal_classifier.train(epochs=30) 
            if success:
                self.after(0, lambda: self.status_label.configure(text="LSTM Model updated! Restart app to activate.", text_color="green"))
            else:
                self.after(0, lambda: self.status_label.configure(text="Training failed. Capture more sequences!", text_color="red"))
        
        threading.Thread(target=_train, daemon=True).start()

    def _recording_thread(self, name):
        self.status_label.configure(text=f"Recording '{name}'... check console/popup", text_color="orange")
        # Initialize a new collector just for this session
        collector = DataCollector(camera_index=self.camera_index)
        collector.record_sign(name)
        self.status_label.configure(text=f"Recording '{name}' complete!", text_color="green")

    def retrain_model(self):
        self.status_label.configure(text="Retraining...", text_color="orange")
        success = self.classifier.train() 
        if success:
            self.classifier.load_model()
            self.status_label.configure(text="Model updated! Ready for translation.", text_color="green")
        else:
            self.status_label.configure(text="Training failed. Record more signs!", text_color="red")

    def start_listening(self):
        if self.speech_handler.is_listening:
            return
        
        # Update UI safely
        if hasattr(self, 'btn_speak') and self.btn_speak.winfo_exists():
            self.btn_speak.configure(text="⌛ Listening...", state="disabled")
        if hasattr(self, 'voice_mic_btn') and self.voice_mic_btn.winfo_exists():
            self.voice_mic_btn.configure(text="🎙️  LISTENING...", fg_color="#8a1a1a")
        if hasattr(self, 'subtitle_label') and self.subtitle_label.winfo_exists():
            self.subtitle_label.configure(text="Wait... preparing mic")
        if hasattr(self, 'voice_subtitle_display') and self.voice_subtitle_display.winfo_exists():
            self.voice_subtitle_display.configure(text="Wait... preparing mic", text_color="#FF4B4B")
            
        def _actually_listen():
            def _set_active_msg():
                if hasattr(self, 'subtitle_label') and self.subtitle_label.winfo_exists():
                    self.subtitle_label.configure(text="🗣️ SPEAK NOW")
                if hasattr(self, 'voice_subtitle_display') and self.voice_subtitle_display.winfo_exists():
                    self.voice_subtitle_display.configure(text="🗣️ SPEAK NOW")
            
            self.after(1000, _set_active_msg) # Give ambient noise 1s then show Speak Now
            self.speech_handler.listen_and_recognize(self.handle_speech_result)

        if self.current_view == "Translation":
            self.append_chat("System: Listening...")
            
        threading.Thread(target=_actually_listen, daemon=True).start()

    def toggle_continuous_listening(self):
        self.is_continuous_listening = not self.is_continuous_listening
        
        def _update_buttons():
            # Update button in whichever view is active
            if hasattr(self, 'voice_mic_btn') and self.voice_mic_btn.winfo_exists():
                if self.is_continuous_listening:
                    self.voice_mic_btn.configure(text="Stop Listening", fg_color="#8a1a1a")
                else:
                    self.voice_mic_btn.configure(text="🎙  Start Listening", fg_color="#1a6a1a")
                    
            if hasattr(self, 'btn_continuous') and self.btn_continuous.winfo_exists():
                if self.is_continuous_listening:
                    self.btn_continuous.configure(text="⏹ Stop Continuous Listen", fg_color="#8a1a1a")
                else:
                    self.btn_continuous.configure(text="🔴 Start Continuous Listen", fg_color="#2a7a2a")
            
            if not self.is_continuous_listening:
                if hasattr(self, 'subtitle_label') and self.subtitle_label.winfo_exists():
                    self.subtitle_label.configure(text="Continuous listening stopped.")
                if hasattr(self, 'voice_subtitle_display') and self.voice_subtitle_display.winfo_exists():
                    self.voice_subtitle_display.configure(text="Stopped.", text_color="#888888")

        self.after(0, _update_buttons)
        if self.is_continuous_listening:
            self.start_listening()

    def push_subtitle(self, text, source="voice"):
        """
        Updates the gold subtitle bar with icons for signs (🤟) or voice (🎤).
        Handles both Translation and Voice Mode views with auto-clear.
        """
        icon = "🎤" if source == "voice" else "🤟"
        labeled_text = f"{icon} {source.upper()}: {text}"
        
        # Cancel any pending clear
        if self.subtitle_clear_job:
            self.after_cancel(self.subtitle_clear_job)
            self.subtitle_clear_job = None

        def _update():
            # Update Translation Subtitle Bar
            if hasattr(self, 'subtitle_label') and self.subtitle_label.winfo_exists():
                self.subtitle_label.configure(text=labeled_text, text_color="#FFD700")
            
            # Update Voice Mode Subtitle Bar
            if hasattr(self, 'voice_subtitle_display') and self.voice_subtitle_display.winfo_exists():
                self.voice_subtitle_display.configure(text=labeled_text, text_color="#FFD700")
            
            # Set timer to clear in 5 seconds
            self.subtitle_clear_job = self.after(5000, self.clear_subtitle_bar)

        self.after(0, _update)

    def clear_subtitle_bar(self):
        """Clears the gold subtitle labels in both views."""
        def _do_clear():
            if hasattr(self, 'subtitle_label') and self.subtitle_label.winfo_exists():
                self.subtitle_label.configure(text="")
            if hasattr(self, 'voice_subtitle_display') and self.voice_subtitle_display.winfo_exists():
                self.voice_subtitle_display.configure(text="")
        self.after(0, _do_clear)

    def toggle_spelling_mode(self):
        self.is_spelling_mode = not self.is_spelling_mode
        if self.is_spelling_mode:
            self.btn_spelling.configure(text="🔤 ABCD Spelling: ON", fg_color="#10D8FF")
            self.status_label.configure(text="Spelling Mode: Move slowly to spell words.", text_color="cyan")
            self.linguistic_engine.clear_char_buffer()
        else:
            self.btn_spelling.configure(text="🔤 ABCD Spelling: OFF", fg_color="#555555")
            self.status_label.configure(text="Gesture Mode: Standard ASL/GSL Active", text_color="white")

    def handle_letter_input(self, letter):
        # Add to linguistic engine char buffer
        word_so_far = self.linguistic_engine.add_char(letter)
        # Get dictionary suggestion
        suggestion = self.linguistic_engine.get_word_suggestion()
        
        # Update UI
        self.prediction_label.configure(text=f"Spelling: {word_so_far}... Suggestion: {suggestion}")
        self.push_subtitle(letter, source="sign")
        self.audio_engine.speak(letter)

    def handle_speech_result(self, text, error=None):
        def _update_ui():
            # Check if button still exists before configuring
            if hasattr(self, 'btn_speak') and self.btn_speak.winfo_exists():
                self.btn_speak.configure(text="🎤 Speak Once", state="normal")
            
            if text:
                self.voice_subtitles.append(text)
                self.push_subtitle(text, source="voice")

                # --- Update Voice Mode History ---
                if hasattr(self, 'voice_history_box') and self.voice_history_box.winfo_exists():
                    self.voice_history_box.configure(state="normal")
                    self.voice_history_box.insert("end", f"• {text}\n")
                    self.voice_history_box.see("end")
                    self.voice_history_box.configure(state="disabled")

                if self.current_view == "Translation":
                    self.append_chat(f"VOICE: {text}")
            else:
                if error:
                    err_msg = f"⚠ {error}"
                    if hasattr(self, 'voice_subtitle_display') and self.voice_subtitle_display.winfo_exists():
                        self.voice_subtitle_display.configure(text=err_msg, text_color="#FF6666")
                    if hasattr(self, 'subtitle_label') and self.subtitle_label.winfo_exists():
                        self.subtitle_label.configure(text=err_msg, text_color="#FF6666")

            # Auto-restart if continuous mode is still on
            if self.is_continuous_listening:
                self.after(300, self.start_listening)

        self.after(0, _update_ui)


    def play_avatar_translation(self, text):
        avatar_sequences = self.translator.text_to_avatar_frames(text)
        if avatar_sequences:
            self.append_chat(f"System: Avatar translating...")
            threading.Thread(target=self.render_avatar_sequence, args=(avatar_sequences,), daemon=True).start()
        else:
            # Fallback to video if no avatar assets
            self.handle_text_input_from_speech(text)

    def render_avatar_sequence(self, sequences):
        self.is_playing_sign = True
        for seq_dir in sequences:
            frames = sorted([f for f in os.listdir(seq_dir) if f.endswith(('.png', '.jpg'))])
            if not frames:
                # If dir exists but empty, maybe show a placeholder
                continue
                
            for frame_file in frames:
                frame_path = os.path.join(seq_dir, frame_file)
                img = Image.open(frame_path).resize((640, 480))
                img_tk = ImageTk.PhotoImage(img)
                self.cam_label.configure(image=img_tk)
                self.cam_label.image = img_tk
                self.update_idletasks()
                time.sleep(0.1) # Simulate animation speed
                
        self.is_playing_sign = False
        self.after(10, self.update_camera)

    def handle_text_input_from_speech(self, text):
        # Specific handler for speech to avoid entry dependency
        videos = self.translator.text_to_sign(text)
        if videos:
            self.append_chat(f"System: Playing translation...")
            threading.Thread(target=self.play_sign_sequence, args=(videos,), daemon=True).start()
        else:
            self.append_chat("System: No visual translation available for this speech.")

    def play_sign_sequence(self, video_paths):
        self.is_playing_sign = True
        for path in video_paths:
            v_cap = cv2.VideoCapture(path)
            while v_cap.isOpened():
                ret, frame = v_cap.read()
                if not ret:
                    break
                
                frame = cv2.cvtColor(frame, cv2.COLOR_BGR2RGB)
                img = Image.fromarray(frame)
                imgtk = ImageTk.PhotoImage(image=img)
                self.cam_label.configure(image=imgtk, text="")
                self.cam_label.image = imgtk
                self.update_idletasks()
                time.sleep(0.03) # ~30FPS
            v_cap.release()
        
        self.is_playing_sign = False
        self.after(10, self.update_camera)

    def update_prediction_display(self):
        # 1. Update Gloss Buffer and get Grammar-Corrected English
        if self.current_sentence:
            latest_gloss = self.current_sentence[-1]
            english_translation = self.linguistic_engine.add_gloss(latest_gloss)
            
            # 2. Update UI
            if hasattr(self, 'prediction_label') and self.prediction_label.winfo_exists():
                self.prediction_label.configure(text=f"English: {english_translation}")
            
            self.push_subtitle(latest_gloss, source="sign") # Show the direct sign word
            
            # 3. Audio feedback
            self.audio_engine.speak(latest_gloss)
            self.append_chat(f"SIGN:  {latest_gloss}")

    def clear_sentence(self):
        self.current_sentence = []
        self.prediction_label.configure(text="English: (Waiting for signs...)")
        self.linguistic_engine.clear()
        self.linguistic_engine.clear_char_buffer()
        self.spelling_last_char = None
        self.clear_subtitle_bar()

    def on_close(self):
        self.stop_camera()
        self.tracker.landmarker.close() # Cleanup MediaPipe
        self.destroy()

if __name__ == "__main__":
    app = SignLanguageApp()
    app.protocol("WM_DELETE_WINDOW", app.on_close)
    app.mainloop()
