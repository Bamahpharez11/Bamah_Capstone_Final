import os
import re

ASSETS_DIR = os.path.join(os.path.dirname(__file__), '..', 'assets')
VIDEOS_DIR = os.path.join(ASSETS_DIR, 'videos')
ALPHABET_DIR = os.path.join(VIDEOS_DIR, 'alphabet')
AVATARS_DIR = os.path.join(ASSETS_DIR, 'avatars')

class TranslatorEngine:
    def __init__(self):
        self.ensure_dirs()
        
    def ensure_dirs(self):
        os.makedirs(VIDEOS_DIR, exist_ok=True)
        os.makedirs(ALPHABET_DIR, exist_ok=True)

        os.makedirs(AVATARS_DIR, exist_ok=True)

    def text_to_avatar_frames(self, text):
        """
        Maps text to a sequence of avatar animation frame directories.
        """
        clean_text = re.sub(r'[^a-zA-Z0-9\s]', '', text).upper()
        words = clean_text.split()
        
        frame_sequences = []
        for word in words:
            word_dir = os.path.join(AVATARS_DIR, word)
            if os.path.exists(word_dir):
                frame_sequences.append(word_dir)
            else:
                # Fallback: maybe we use a general fingerspelling avatar set?
                # For now just log or skip
                print(f"No avatar assets for word: {word}")
        
        return frame_sequences

    def text_to_sign(self, text):
        """
        Converts text string into a list of video file paths.
        Supports both whole words and alphabet fallback.
        """
        clean_text = re.sub(r'[^a-zA-Z\s]', '', text).upper()
        words = clean_text.split()
        
        sequence_paths = []
        for word in words:
            word_file = os.path.join(VIDEOS_DIR, f"{word}.mp4")
            if os.path.exists(word_file):
                sequence_paths.append(word_file)
            else:
                # Fallback to fingerspelling
                for char in word:
                    char_file = os.path.join(ALPHABET_DIR, f"{char}.mp4")
                    if os.path.exists(char_file):
                        sequence_paths.append(char_file)
        
        return sequence_paths

    def get_available_words(self):
        """Returns list of words available in the dictionary"""
        if not os.path.exists(VIDEOS_DIR):
            return []
        files = os.listdir(VIDEOS_DIR)
        words = [f.split('.')[0] for f in files if f.endswith('.mp4')]
        return sorted(words)

if __name__ == "__main__":
    engine = TranslatorEngine()
    print("Available words:", engine.get_available_words())
    # Test path resolution (won't find files yet but logic runs)
    print("Plan for 'HELLO WORLD':", engine.text_to_sign("HELLO WORLD"))
