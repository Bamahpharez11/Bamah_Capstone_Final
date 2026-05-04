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
            ("THANK_YOU",): "Thank you.",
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
        }
        
        self.gloss_buffer = []
        self.max_buffer_size = 5

    def add_gloss(self, gloss):
        # Only add if it's different from the last one to avoid repeating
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
        # Capitalize first word and add a space
        return " ".join(self.gloss_buffer).capitalize()

    def clear(self):
        self.gloss_buffer = []
