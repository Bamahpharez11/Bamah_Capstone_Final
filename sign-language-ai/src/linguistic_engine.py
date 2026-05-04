class LinguisticEngine:
    def __init__(self):
        # A simple mapping for ASL Gloss sequences to English
        # Pattern: (tuple of glosses) -> "Natural English"
        self.grammar_rules = {
            ("ME", "GO", "STORE"): "I am going to the store.",
            ("YOU", "NAME", "WHAT"): "What is your name?",
            ("ME", "EAT", "APPLE"): "I am eating an apple.",
            ("PLEASE", "HELP", "ME"): "Please help me.",
            ("HELLO", "HOW", "YOU"): "Hello, how are you?",
            ("SORRY", "NOT", "KNOW"): "Sorry, I don't know.",
            ("YOU", "WANT", "WATER"): "Do you want some water?",
            ("HOW", "YOU"): "How are you?",
            ("WHERE", "YOU"): "Where are you?",
            ("YES",): "Yes.",
            ("NO",): "No.",
            ("THANK YOU",): "Thank you.",
            ("PLEASE",): "Please.",
            ("HELLO",): "Hello!",
            ("GOOD",): "Good.",
            ("BAD",): "Bad.",
            ("SORRY",): "Sorry.",
            ("1",): "One",
            ("2",): "Two",
            ("3",): "Three",
            ("4",): "Four",
            ("5",): "Five",
            ("YOU",): "you",
            ("ME",): "I",
            ("WATER",): "water",
            ("FOOD",): "food",
            ("OK",): "OK",
            ("STOP",): "Stop.",
            ("GOOD",): "Good.",
            ("BAD",): "Bad.",
        }
        
        self.gloss_buffer = []
        self.char_buffer = []
        self.max_buffer_size = 5
        self.dictionary_path = "/usr/share/dict/words"
        self.common_words = self._load_dictionary()

    def _load_dictionary(self):
        try:
            with open(self.dictionary_path, 'r') as f:
                return set(word.strip().upper() for word in f.readlines() if len(word.strip()) > 2)
        except:
            return {"APPLE", "BANANA", "CAT", "DOG", "HELLO", "WATER", "STORE"}

    def add_char(self, char):
        if not self.char_buffer or self.char_buffer[-1] != char:
            self.char_buffer.append(char)
        return "".join(self.char_buffer)

    def get_word_suggestion(self):
        if not self.char_buffer: return ""
        prefix = "".join(self.char_buffer).upper()
        # Find first word that starts with this prefix
        for word in self.common_words:
            if word.startswith(prefix):
                return word
        return prefix

    def clear_char_buffer(self):
        self.char_buffer = []

    def add_gloss(self, gloss):
        if not self.gloss_buffer or self.gloss_buffer[-1] != gloss:
            self.gloss_buffer.append(gloss)
            if len(self.gloss_buffer) > self.max_buffer_size:
                self.gloss_buffer.pop(0)
        
        return self.get_translation()

    def get_translation(self):
        if not self.gloss_buffer:
            return ""
            
        # Try to find a matching rule for the current buffer
        # We try from longest to shortest match
        for size in range(len(self.gloss_buffer), 1, -1):
            pattern = tuple(self.gloss_buffer[-size:])
            if pattern in self.grammar_rules:
                return self.grammar_rules[pattern]
        
        # Fallback: Just return the concatenated glosses
        return " ".join(self.gloss_buffer)

    def clear(self):
        self.gloss_buffer = []

if __name__ == "__main__":
    engine = LinguisticEngine()
    engine.add_gloss("ME")
    engine.add_gloss("GO")
    print(engine.add_gloss("STORE")) # Expected: I am going to the store.
