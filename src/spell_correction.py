import re
import string
from collections import Counter
import Levenshtein
import json
import os

class SpellCorrector:
    """Spell correction for OCR text using edit distance and domain dictionary"""
    
    def __init__(self, domain_dict_path=None):
        # Banking domain specific words
        self.banking_terms = {
            'account', 'balance', 'deposit', 'withdrawal', 'transfer', 'payment',
            'check', 'cheque', 'savings', 'checking', 'current', 'statement',
            'branch', 'routing', 'swift', 'iban', 'sort', 'code', 'number',
            'name', 'address', 'phone', 'email', 'date', 'amount', 'currency',
            'bank', 'credit', 'debit', 'card', 'transaction', 'reference',
            'signature', 'authorized', 'payee', 'payer', 'memo', 'description'
        }
        
        # Common words that appear in documents
        self.common_words = {
            'the', 'and', 'for', 'are', 'but', 'not', 'you', 'all', 'can', 'had',
            'her', 'was', 'one', 'our', 'out', 'day', 'get', 'has', 'him', 'his',
            'how', 'man', 'new', 'now', 'old', 'see', 'two', 'way', 'who', 'boy',
            'did', 'its', 'let', 'put', 'say', 'she', 'too', 'use', 'from', 'have',
            'they', 'know', 'want', 'been', 'good', 'much', 'some', 'time', 'very',
            'when', 'come', 'here', 'just', 'like', 'long', 'make', 'many', 'over',
            'such', 'take', 'than', 'them', 'well', 'were', 'what', 'year', 'your',
            'work', 'life', 'only', 'think', 'first', 'after', 'back', 'other',
            'many', 'most', 'give', 'right', 'under', 'three', 'never', 'should',
            'every', 'those', 'while', 'where', 'state', 'still', 'public'
        }
        
        # Numbers and common patterns
        self.number_patterns = {
            r'\d+': 'NUMBER',
            r'\d{4}-\d{4}-\d{4}-\d{4}': 'CARD_NUMBER',
            r'\d{3}-\d{2}-\d{4}': 'SSN',
            r'\d{9}': 'ROUTING_NUMBER',
            r'\$\d+\.?\d*': 'AMOUNT',
            r'\d{1,2}/\d{1,2}/\d{4}': 'DATE'
        }
        
        # Combine all dictionaries
        self.dictionary = self.banking_terms.union(self.common_words)
        
        # Load additional domain dictionary if provided
        if domain_dict_path and os.path.exists(domain_dict_path):
            self.load_domain_dictionary(domain_dict_path)
        
        # Character confusion matrix for OCR errors
        self.confusion_matrix = {
            '0': ['O', 'o', 'Q'],
            'O': ['0', 'o', 'Q'],
            'o': ['0', 'O', 'a'],
            '1': ['l', 'I', '|'],
            'l': ['1', 'I', '|'],
            'I': ['1', 'l', '|'],
            '5': ['S', 's'],
            'S': ['5', 's'],
            's': ['S', '5'],
            '8': ['B'],
            'B': ['8'],
            '6': ['G'],
            'G': ['6'],
            '2': ['Z'],
            'Z': ['2'],
            'rn': ['m'],
            'm': ['rn', 'nn'],
            'cl': ['d'],
            'd': ['cl']
        }
    
    def load_domain_dictionary(self, dict_path):
        """Load additional domain-specific dictionary"""
        try:
            with open(dict_path, 'r') as f:
                additional_words = json.load(f)
                if isinstance(additional_words, list):
                    self.dictionary.update(set(additional_words))
                elif isinstance(additional_words, dict):
                    self.dictionary.update(set(additional_words.keys()))
            print(f"Loaded {len(additional_words)} additional words")
        except Exception as e:
            print(f"Failed to load domain dictionary: {e}")
    
    def preprocess_text(self, text):
        """Clean and preprocess text before correction"""
        # Remove extra whitespace
        text = re.sub(r'\s+', ' ', text.strip())
        
        # Fix common OCR spacing issues
        text = re.sub(r'(\d)\s+(\d)', r'\1\2', text)  # Numbers split by spaces
        text = re.sub(r'([A-Za-z])\s+([A-Za-z])', lambda m: m.group(1) + m.group(2) 
                     if len(m.group(1)) == 1 and len(m.group(2)) == 1 else m.group(0), text)
        
        return text
    
    def correct_ocr_confusions(self, text):
        """Correct common OCR character confusions"""
        corrected = text
        
        for correct_char, confused_chars in self.confusion_matrix.items():
            for confused_char in confused_chars:
                # Simple replacement (could be improved with context)
                if len(confused_char) > 1:  # Multi-character confusions
                    corrected = corrected.replace(confused_char, correct_char)
        
        return corrected
    
    def extract_words(self, text):
        """Extract words from text, preserving special patterns"""
        # First, protect special patterns
        protected_patterns = {}
        pattern_id = 0
        
        for pattern, name in self.number_patterns.items():
            matches = re.finditer(pattern, text)
            for match in matches:
                placeholder = f"__PROTECTED_{pattern_id}__"
                protected_patterns[placeholder] = match.group()
                text = text.replace(match.group(), placeholder, 1)
                pattern_id += 1
        
        # Extract words
        words = re.findall(r'\b\w+\b', text.lower())
        
        return words, protected_patterns, text
    
    def get_candidates(self, word, max_distance=2):
        """Get spelling correction candidates using edit distance"""
        candidates = []
        
        # Exact match
        if word in self.dictionary:
            return [(word, 0)]
        
        # Find candidates within edit distance
        for dict_word in self.dictionary:
            distance = Levenshtein.distance(word, dict_word)
            if distance <= max_distance:
                candidates.append((dict_word, distance))
        
        # Sort by edit distance
        candidates.sort(key=lambda x: x[1])
        
        return candidates[:5]  # Return top 5 candidates
    
    def correct_word(self, word, context_words=None):
        """Correct a single word"""
        original_word = word
        word_lower = word.lower()
        
        # Skip if it's a number or special pattern
        if re.match(r'^\d+$', word) or re.match(r'^\$\d+\.?\d*$', word):
            return original_word, 1.0
        
        # Get candidates
        candidates = self.get_candidates(word_lower)
        
        if not candidates:
            return original_word, 0.0
        
        # If exact match found
        if candidates[0][1] == 0:
            return original_word, 1.0
        
        # Choose best candidate
        best_candidate, distance = candidates[0]
        
        # Calculate confidence based on edit distance
        max_len = max(len(word_lower), len(best_candidate))
        confidence = 1.0 - (distance / max_len)
        
        # Apply context scoring if available
        if context_words and len(context_words) > 1:
            context_score = self.calculate_context_score(best_candidate, context_words)
            confidence = (confidence + context_score) / 2
        
        # Preserve original case if confidence is high enough
        if confidence > 0.7:
            if original_word.isupper():
                return best_candidate.upper(), confidence
            elif original_word.istitle():
                return best_candidate.title(), confidence
            else:
                return best_candidate, confidence
        
        return original_word, 0.0
    
    def calculate_context_score(self, word, context_words):
        """Calculate context-based scoring for word correction"""
        # Simple context scoring based on word co-occurrence
        # In a production system, this could use more sophisticated NLP
        
        banking_context_score = 0.0
        
        # Check if context contains banking terms
        context_banking_terms = sum(1 for w in context_words if w.lower() in self.banking_terms)
        if context_banking_terms > 0 and word.lower() in self.banking_terms:
            banking_context_score = 0.3
        
        return banking_context_score
    
    def correct_text(self, text, confidence_threshold=0.5):
        """Correct entire text with confidence scoring"""
        if not text.strip():
            return text, 1.0
        
        # Preprocess
        text = self.preprocess_text(text)
        text = self.correct_ocr_confusions(text)
        
        # Extract words and protected patterns
        words, protected_patterns, modified_text = self.extract_words(text)
        
        corrected_words = []
        confidences = []
        
        for i, word in enumerate(words):
            # Get context words (previous and next)
            context_start = max(0, i - 2)
            context_end = min(len(words), i + 3)
            context = words[context_start:context_end]
            
            corrected_word, confidence = self.correct_word(word, context)
            
            # Only apply correction if confidence is above threshold
            if confidence >= confidence_threshold:
                corrected_words.append(corrected_word)
            else:
                corrected_words.append(word)
            
            confidences.append(confidence)
        
        # Reconstruct text
        corrected_text = ' '.join(corrected_words)
        
        # Restore protected patterns
        for placeholder, original in protected_patterns.items():
            corrected_text = corrected_text.replace(placeholder, original)
        
        # Calculate overall confidence
        overall_confidence = sum(confidences) / len(confidences) if confidences else 0.0
        
        return corrected_text, overall_confidence
    
    def correct_extracted_fields(self, fields_dict):
        """Correct specific extracted fields from documents"""
        corrected_fields = {}
        
        for field_name, field_value in fields_dict.items():
            if isinstance(field_value, str) and field_value.strip():
                # Apply different correction strategies based on field type
                if 'amount' in field_name.lower() or 'balance' in field_name.lower():
                    # For amounts, be more conservative
                    corrected, confidence = self.correct_text(field_value, confidence_threshold=0.8)
                elif 'account' in field_name.lower() or 'number' in field_name.lower():
                    # For account numbers, minimal correction
                    corrected, confidence = self.correct_text(field_value, confidence_threshold=0.9)
                else:
                    # For text fields, standard correction
                    corrected, confidence = self.correct_text(field_value, confidence_threshold=0.6)
                
                corrected_fields[field_name] = {
                    'original': field_value,
                    'corrected': corrected,
                    'confidence': confidence
                }
            else:
                corrected_fields[field_name] = {
                    'original': field_value,
                    'corrected': field_value,
                    'confidence': 1.0
                }
        
        return corrected_fields

def test_spell_corrector():
    """Test the spell correction functionality"""
    corrector = SpellCorrector()
    
    # Test cases with common OCR errors
    test_cases = [
        "Acc0unt Number: l234567890",
        "Ba1ance: $1,25O.00",
        "Nam3: J0hn D0e",
        "Addres5: 123 Main 5treet",
        "rncney transfer t0 savings acc0unt"
    ]
    
    print("Spell Correction Test Results:")
    print("-" * 50)
    
    for test_text in test_cases:
        corrected, confidence = corrector.correct_text(test_text)
        print(f"Original:  {test_text}")
        print(f"Corrected: {corrected}")
        print(f"Confidence: {confidence:.2f}")
        print("-" * 30)

if __name__ == "__main__":
    test_spell_corrector()