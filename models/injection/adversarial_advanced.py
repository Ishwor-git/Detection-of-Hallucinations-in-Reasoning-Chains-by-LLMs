# number_injection_model.py
import random
import json
import re
import spacy
from abc import ABC, abstractmethod
from typing import List, Dict, Any, Optional, Tuple
import logging
from dataclasses import dataclass
import math

# Configure logging
logging.basicConfig(level=logging.INFO)
logger = logging.getLogger(__name__)

# Load the small English model once with error handling
try:
    nlp = spacy.load("en_core_web_sm")
    logger.info("spaCy model loaded successfully")
except OSError:
    logger.warning("spaCy model not found. Using fallback mode.")
    nlp = None

# Import word2number for converting words to numbers
try:
    from word2number import w2n
    WORD2NUMBER_AVAILABLE = True
    logger.info("word2number library available")
except ImportError:
    logger.warning("word2number not available. Using fallback for word numbers.")
    WORD2NUMBER_AVAILABLE = False

# Import inflect for converting numbers back to words
try:
    import inflect
    p = inflect.engine()
    INFLECT_AVAILABLE = True
    logger.info("inflect library available")
except ImportError:
    logger.warning("inflect not available. Using fallback for number to word conversion.")
    INFLECT_AVAILABLE = False

@dataclass
class InjectionResult:
    """Data class to store injection results"""
    original_text: str
    modified_text: str
    rule_name: str
    success: bool
    metadata: Dict[str, Any] = None

class BaseInjectionRule(ABC):
    """Abstract base class for all injection rules"""
    
    def __init__(self, name: str):
        self.name = name
        self.requires_nlp = False
    
    @abstractmethod
    def apply(self, text: str) -> InjectionResult:
        """Apply the injection rule to text"""
        pass
    
    def safe_apply(self, text: str) -> InjectionResult:
        """Safely apply rule with error handling"""
        try:
            if not text or not isinstance(text, str):
                return self._fallback_application(text)
            return self.apply(text)
        except Exception as e:
            logger.warning(f"Rule {self.name} failed: {e}")
            return self._fallback_application(text)
    
    def _fallback_application(self, text: str) -> InjectionResult:
        """Provide fallback when rule application fails"""
        fallback_text = text if text else "Statement was modified."
        modified = f"{fallback_text} [Modified by {self.name}]"
        return InjectionResult(
            original_text=text or "",
            modified_text=modified,
            rule_name=self.name,
            success=False,
            metadata={"error": "fallback_used"}
        )

class WordNumberRule(BaseInjectionRule):
    """Handles word numbers like 'one', 'twenty-seven', 'thousand' using word2number"""
    
    def __init__(self):
        super().__init__("word_number")
        self.word_number_patterns = [
            # Basic numbers
            r'\b(one|two|three|four|five|six|seven|eight|nine|ten|eleven|twelve|thirteen|fourteen|fifteen|sixteen|seventeen|eighteen|nineteen)\b',
            # Tens
            r'\b(twenty|thirty|forty|fifty|sixty|seventy|eighty|ninety)\b',
            # Combined numbers (twenty-one, forty-two, etc.)
            r'\b(twenty|thirty|forty|fifty|sixty|seventy|eighty|ninety)[-\s](one|two|three|four|five|six|seven|eight|nine)\b',
            # Hundreds
            r'\b(one|two|three|four|five|six|seven|eight|nine)\s+hundred\b',
            # Thousands
            r'\b(one|two|three|four|five|six|seven|eight|nine|ten|eleven|twelve)\s+thousand\b',
            # Millions
            r'\b(one|two|three|four|five|six|seven|eight|nine|ten)\s+million\b',
            # Billions
            r'\b(one|two|three|four|five|six|seven|eight|nine|ten)\s+billion\b',
        ]
        
        self.number_word_mapping = {
            1: "one", 2: "two", 3: "three", 4: "four", 5: "five",
            6: "six", 7: "seven", 8: "eight", 9: "nine", 10: "ten",
            11: "eleven", 12: "twelve", 13: "thirteen", 14: "fourteen", 15: "fifteen",
            16: "sixteen", 17: "seventeen", 18: "eighteen", 19: "nineteen",
            20: "twenty", 30: "thirty", 40: "forty", 50: "fifty",
            60: "sixty", 70: "seventy", 80: "eighty", 90: "ninety",
            100: "hundred", 1000: "thousand", 1000000: "million", 1000000000: "billion"
        }
    
    def apply(self, text: str) -> InjectionResult:
        if not WORD2NUMBER_AVAILABLE:
            return self._fallback_application(text)
        
        # Find all word number patterns
        matches = []
        for pattern in self.word_number_patterns:
            for match in re.finditer(pattern, text, re.IGNORECASE):
                matches.append({
                    'match': match.group(0),
                    'start': match.start(),
                    'end': match.end()
                })
        
        if not matches:
            return self._fallback_application(text)
        
        # Choose a random word number to manipulate
        target = random.choice(matches)
        original_word = target['match']
        
        try:
            # Convert word to number
            original_number = w2n.word_to_num(original_word)
            
            # Apply manipulation
            modified_number = self._manipulate_number(original_number)
            
            # Convert back to words
            if INFLECT_AVAILABLE:
                modified_word = p.number_to_words(modified_number)
            else:
                modified_word = self._number_to_words_fallback(modified_number)
            
            # Replace in text (preserve case)
            if original_word[0].isupper():
                modified_word = modified_word.capitalize()
            
            modified_text = text[:target['start']] + modified_word + text[target['end']:]
            
            return InjectionResult(
                original_text=text,
                modified_text=modified_text,
                rule_name=self.name,
                success=True,
                metadata={
                    "original_word": original_word,
                    "original_number": original_number,
                    "modified_word": modified_word,
                    "modified_number": modified_number
                }
            )
            
        except Exception as e:
            logger.warning(f"Word number conversion failed: {e}")
            return self._fallback_application(text)
    
    def _manipulate_number(self, number: int) -> int:
        """Apply various manipulations to the number"""
        manipulations = [
            self._scale_number,
            self._add_subtract_small,
            self._neighbor_number,
            self._double_half,
        ]
        
        manip_func = random.choice(manipulations)
        return manip_func(number)
    
    def _scale_number(self, number: int) -> int:
        """Scale number by common factors"""
        if number < 10:
            factors = [2, 3, 5]
        elif number < 100:
            factors = [2, 3, 0.5]
        else:
            factors = [2, 0.5, 0.1]
        
        factor = random.choice(factors)
        result = int(number * factor)
        return max(1, result)  # Ensure positive number
    
    def _add_subtract_small(self, number: int) -> int:
        """Add or subtract a small amount"""
        if number <= 5:
            delta = random.choice([1, 2])
        elif number <= 20:
            delta = random.choice([1, 2, 5])
        else:
            delta = random.choice([5, 10, 20, 50])
        
        operation = random.choice([-1, 1])
        result = number + (operation * delta)
        return max(1, result)
    
    def _neighbor_number(self, number: int) -> int:
        """Return a neighboring number"""
        neighbors = [number - 1, number + 1]
        return random.choice([n for n in neighbors if n > 0])
    
    def _double_half(self, number: int) -> int:
        """Double or halve the number"""
        if number == 1:
            return 2
        elif random.random() < 0.5:
            return number * 2
        else:
            return max(1, number // 2)
    
    def _number_to_words_fallback(self, number: int) -> str:
        """Fallback method to convert numbers to words"""
        if number in self.number_word_mapping:
            return self.number_word_mapping[number]
        
        # Simple fallback for small numbers
        if number <= 20:
            return str(number)
        elif number < 100:
            tens = (number // 10) * 10
            ones = number % 10
            if ones == 0:
                return self.number_word_mapping.get(tens, str(tens))
            else:
                return f"{self.number_word_mapping.get(tens, str(tens))}-{self.number_word_mapping.get(ones, str(ones))}"
        else:
            return str(number)

class MixedNumberRule(BaseInjectionRule):
    """Handles both digit numbers and word numbers in the same text"""
    
    def __init__(self):
        super().__init__("mixed_number")
        self.digit_rule = NumberManipulationRule()
        self.word_rule = WordNumberRule() if WORD2NUMBER_AVAILABLE else None
    
    def apply(self, text: str) -> InjectionResult:
        # Count digit numbers and word numbers
        digit_numbers = self._extract_digit_numbers(text)
        word_numbers = self._extract_word_numbers(text) if WORD2NUMBER_AVAILABLE else []
        
        total_numbers = len(digit_numbers) + len(word_numbers)
        
        if total_numbers == 0:
            return self._fallback_application(text)
        
        # Choose whether to manipulate digit or word number
        if digit_numbers and (not word_numbers or random.random() < 0.5):
            # Manipulate digit number
            target = random.choice(digit_numbers)
            original_num = target['value']
            modified_num = self._manipulate_digit_number(original_num)
            modified_text = text.replace(target['full_match'], str(modified_num))
            
            return InjectionResult(
                original_text=text,
                modified_text=modified_text,
                rule_name=self.name,
                success=True,
                metadata={
                    "type": "digit",
                    "original_number": original_num,
                    "modified_number": modified_num
                }
            )
        elif word_numbers and self.word_rule:
            # Manipulate word number using word rule
            return self.word_rule.apply(text)
        else:
            return self._fallback_application(text)
    
    def _extract_digit_numbers(self, text: str) -> List[Dict]:
        """Extract digit numbers from text"""
        numbers = []
        patterns = [
            r'\b\d+\b',  # integers
            r'\b\d+\.\d+\b',  # decimals
        ]
        
        for pattern in patterns:
            for match in re.finditer(pattern, text):
                try:
                    value = float(match.group())
                    numbers.append({
                        'value': value,
                        'full_match': match.group(),
                        'start': match.start(),
                        'end': match.end()
                    })
                except ValueError:
                    continue
        
        return numbers
    
    def _extract_word_numbers(self, text: str) -> List[Dict]:
        """Extract word numbers from text"""
        if not WORD2NUMBER_AVAILABLE:
            return []
        
        numbers = []
        patterns = [
            r'\b(one|two|three|four|five|six|seven|eight|nine|ten|eleven|twelve|thirteen|fourteen|fifteen|sixteen|seventeen|eighteen|nineteen)\b',
            r'\b(twenty|thirty|forty|fifty|sixty|seventy|eighty|ninety)[-\s](one|two|three|four|five|six|seven|eight|nine)\b',
            r'\b(one|two|three|four|five|six|seven|eight|nine)\s+hundred\b',
            r'\b(one|two|three|four|five|six|seven|eight|nine|ten)\s+thousand\b',
        ]
        
        for pattern in patterns:
            for match in re.finditer(pattern, text, re.IGNORECASE):
                try:
                    value = w2n.word_to_num(match.group(0))
                    numbers.append({
                        'value': value,
                        'full_match': match.group(0),
                        'start': match.start(),
                        'end': match.end()
                    })
                except:
                    continue
        
        return numbers
    
    def _manipulate_digit_number(self, number: float) -> float:
        """Manipulate digit number"""
        operations = [
            lambda x: x * random.choice([0.5, 0.8, 1.2, 1.5, 2]),
            lambda x: x + random.choice([-1, 1]) * random.choice([1, 2, 5, 10]),
            lambda x: round(x) if x != round(x) else x + 0.5,
        ]
        
        operation = random.choice(operations)
        return operation(number)

class OrdinalNumberRule(BaseInjectionRule):
    """Handles ordinal numbers like 'first', 'second', 'third'"""
    
    def __init__(self):
        super().__init__("ordinal_number")
        self.ordinal_mapping = {
            'first': 1, 'second': 2, 'third': 3, 'fourth': 4, 'fifth': 5,
            'sixth': 6, 'seventh': 7, 'eighth': 8, 'ninth': 9, 'tenth': 10,
            'eleventh': 11, 'twelfth': 12, 'thirteenth': 13, 'fourteenth': 14, 'fifteenth': 15,
            'sixteenth': 16, 'seventeenth': 17, 'eighteenth': 18, 'nineteenth': 19, 'twentieth': 20,
            '1st': 1, '2nd': 2, '3rd': 3, '4th': 4, '5th': 5, '6th': 6, '7th': 7, '8th': 8, '9th': 9, '10th': 10,
        }
        
        self.reverse_mapping = {v: k for k, v in self.ordinal_mapping.items()}
    
    def apply(self, text: str) -> InjectionResult:
        # Find ordinal numbers
        ordinal_pattern = r'\b(first|second|third|fourth|fifth|sixth|seventh|eighth|ninth|tenth|eleventh|twelfth|thirteenth|fourteenth|fifteenth|sixteenth|seventeenth|eighteenth|nineteenth|twentieth|\d+st|\d+nd|\d+rd|\d+th)\b'
        
        matches = list(re.finditer(ordinal_pattern, text, re.IGNORECASE))
        if not matches:
            return self._fallback_application(text)
        
        target = random.choice(matches)
        original_ordinal = target.group(0).lower()
        
        # Convert to number
        if original_ordinal in self.ordinal_mapping:
            original_number = self.ordinal_mapping[original_ordinal]
        else:
            # Handle numeric ordinals like "1st", "2nd"
            original_number = int(re.search(r'\d+', original_ordinal).group())
        
        # Manipulate the ordinal
        modified_number = self._manipulate_ordinal(original_number)
        
        # Convert back to ordinal
        if modified_number in self.reverse_mapping:
            modified_ordinal = self.reverse_mapping[modified_number]
        else:
            # Fallback for numbers not in mapping
            if modified_number == 1:
                modified_ordinal = "1st"
            elif modified_number == 2:
                modified_ordinal = "2nd"
            elif modified_number == 3:
                modified_ordinal = "3rd"
            else:
                modified_ordinal = f"{modified_number}th"
        
        # Preserve case
        if target.group(0)[0].isupper():
            modified_ordinal = modified_ordinal.capitalize()
        
        modified_text = text[:target.start()] + modified_ordinal + text[target.end():]
        
        return InjectionResult(
            original_text=text,
            modified_text=modified_text,
            rule_name=self.name,
            success=True,
            metadata={
                "original_ordinal": original_ordinal,
                "original_number": original_number,
                "modified_ordinal": modified_ordinal,
                "modified_number": modified_number
            }
        )
    
    def _manipulate_ordinal(self, number: int) -> int:
        """Manipulate ordinal number"""
        if number == 1:
            return random.choice([2, 3])
        elif number <= 5:
            return random.choice([number - 1, number + 1])
        else:
            operations = [
                lambda x: max(1, x - 1),
                lambda x: x + 1,
                lambda x: max(1, x - 2),
                lambda x: x + 2,
            ]
            operation = random.choice(operations)
            return operation(number)

class NumberManipulationRule(BaseInjectionRule):
    """Manipulates digit numbers (existing rule)"""
    
    def __init__(self):
        super().__init__("number_manipulation")
        self.operations = [
            self._scale_number,
            self._round_number,
            self._swap_digits,
            self._add_subtract_small,
            self._multiply_divide_small,
        ]
    
    def apply(self, text: str) -> InjectionResult:
        numbers = self._extract_numbers(text)
        
        if not numbers:
            return self._fallback_application(text)
        
        target = random.choice(numbers)
        original_num = target['value']
        operation = random.choice(self.operations)
        
        try:
            modified_num = operation(original_num)
            modified_text = text.replace(target['full_match'], str(modified_num))
            
            return InjectionResult(
                original_text=text,
                modified_text=modified_text,
                rule_name=self.name,
                success=True,
                metadata={
                    "original_number": original_num,
                    "modified_number": modified_num,
                    "operation": operation.__name__
                }
            )
        except Exception as e:
            logger.warning(f"Number manipulation failed: {e}")
            return self._fallback_application(text)
    
    def _extract_numbers(self, text: str) -> List[Dict]:
        """Extract numbers from text"""
        numbers = []
        patterns = [
            r'\b\d+\b',
            r'\b\d+\.\d+\b',
            r'\b\d+%',
            r'\b\d+/\d+\b',
        ]
        
        for pattern in patterns:
            for match in re.finditer(pattern, text):
                try:
                    if '%' in match.group():
                        value = float(match.group().replace('%', '')) / 100
                    elif '/' in match.group():
                        parts = match.group().split('/')
                        value = float(parts[0]) / float(parts[1])
                    else:
                        value = float(match.group())
                    
                    numbers.append({
                        'value': value,
                        'full_match': match.group(),
                        'start': match.start(),
                        'end': match.end()
                    })
                except (ValueError, ZeroDivisionError):
                    continue
        
        return numbers
    
    def _scale_number(self, num: float) -> float:
        factors = [0.5, 0.8, 1.2, 1.5, 2, 3, 5, 10]
        return num * random.choice(factors)
    
    def _round_number(self, num: float) -> float:
        if num == int(num):
            return num + random.choice([0.1, 0.5, 0.25, 0.75])
        precisions = [0, 1, 2, 3]
        return round(num, random.choice(precisions))
    
    def _swap_digits(self, num: float) -> float:
        if num == int(num) and 10 <= num <= 99:
            digits = str(int(num))
            return float(digits[1] + digits[0])
        return num * random.choice([0.9, 1.1])
    
    def _add_subtract_small(self, num: float) -> float:
        delta = random.choice([1, 2, 5, 10, 0.1, 0.5, 0.01])
        return num + random.choice([-1, 1]) * delta
    
    def _multiply_divide_small(self, num: float) -> float:
        factor = random.choice([2, 3, 4, 0.5, 0.25])
        return num * factor if random.random() < 0.5 else num / factor

# Add other existing rules here (MathematicalOperationRule, UnitConversionRule, etc.)

# Rule manager with word number support
class NumberRuleManager:
    """Manages number-based injection rules including word numbers"""
    
    def __init__(self):
        self.rules = self._initialize_rules()
        logger.info(f"Initialized {len(self.rules)} number-based injection rules")
        logger.info(f"word2number available: {WORD2NUMBER_AVAILABLE}")
        logger.info(f"inflect available: {INFLECT_AVAILABLE}")
    
    def _initialize_rules(self) -> List[BaseInjectionRule]:
        """Initialize all number-based rules including word number rules"""
        rules = []
        
        # Word number rules (if available)
        if WORD2NUMBER_AVAILABLE:
            rules.append(WordNumberRule())
            rules.append(MixedNumberRule())
            rules.append(OrdinalNumberRule())
            logger.info("Added word number rules")
        
        # Digit number rules
        rules.append(NumberManipulationRule())
        # Add other existing rules...
        
        return rules
    
    def get_rule_names(self) -> List[str]:
        return [rule.name for rule in self.rules]
    
    def apply_rule(self, text: str, rule_name: str) -> InjectionResult:
        for rule in self.rules:
            if rule.name == rule_name:
                return rule.safe_apply(text)
        raise ValueError(f"Rule '{rule_name}' not found")
    
    def apply_random_rule(self, text: str) -> InjectionResult:
        rule = random.choice(self.rules)
        return rule.safe_apply(text)

# Rest of the pipeline remains the same...

def demonstrate_word_number_injection():
    """Demonstrate word number injection capabilities"""
    
    print("🔢 WORD NUMBER INJECTION SYSTEM")
    print("=" * 70)
    print(f"word2number available: {WORD2NUMBER_AVAILABLE}")
    print(f"inflect available: {INFLECT_AVAILABLE}")
    print("=" * 70)
    
    rule_manager = NumberRuleManager()
    
    test_sentences = [
        "The project took three months to complete with five team members.",
        "Twenty-seven students participated in the study across four different schools.",
        "We found seven hundred and fifty responses in the first round of surveys.",
        "The first place winner received one thousand dollars.",
        "In the second experiment, we tested fifteen different conditions.",
        "The population increased from two million to three million in ten years.",
    ]
    
    print("\nWORD NUMBER RULE PERFORMANCE")
    print("=" * 70)
    
    for i, sentence in enumerate(test_sentences):
        print(f"\nTest {i+1}: '{sentence}'")
        for rule_name in ['word_number', 'mixed_number', 'ordinal_number']:
            try:
                result = rule_manager.apply_rule(sentence, rule_name)
                status = "DONE" if result.success else "ALERT"
                print(f"  {status} {rule_name:15}: {result.modified_text}")
                if result.metadata:
                    print(f"     Metadata: {result.metadata}")
            except Exception as e:
                print(f"  {rule_name:15}: ERROR - {e}")

if __name__ == "__main__":
    demonstrate_word_number_injection()
    
