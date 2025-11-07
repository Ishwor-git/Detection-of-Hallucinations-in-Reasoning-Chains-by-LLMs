# external_library_injection_model.py
import random
import json
import re
import spacy
from abc import ABC, abstractmethod
from typing import List, Dict, Any, Optional, Tuple
import logging
from dataclasses import dataclass
import requests
import time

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

# Import external libraries with fallbacks
try:
    from nltk.corpus import wordnet
    import nltk
    NLTK_AVAILABLE = True
    # Download required NLTK data
    try:
        nltk.data.find('corpora/wordnet')
    except LookupError:
        nltk.download('wordnet')
except ImportError:
    logger.warning("NLTK not available. Using fallback antonym methods.")
    NLTK_AVAILABLE = False

try:
    import transformers
    from transformers import pipeline
    TRANSFORMERS_AVAILABLE = True
except ImportError:
    logger.warning("Transformers not available. Using fallback sequitur methods.")
    TRANSFORMERS_AVAILABLE = False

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

class NLTKAntonymRule(BaseInjectionRule):
    """Uses NLTK WordNet for sophisticated antonym detection and swapping"""
    
    def __init__(self):
        super().__init__("nltk_antonym")
        self.fallback_antonyms = {
            "good": "bad", "bad": "good", "big": "small", "small": "big",
            "hot": "cold", "cold": "hot", "fast": "slow", "slow": "fast",
            "true": "false", "false": "true", "beautiful": "ugly", "ugly": "beautiful",
            "rich": "poor", "poor": "rich", "strong": "weak", "weak": "strong",
            "happy": "sad", "sad": "happy", "smart": "stupid", "stupid": "smart",
            "hard": "easy", "easy": "hard", "high": "low", "low": "high",
            "long": "short", "short": "long", "wide": "narrow", "narrow": "wide",
            "heavy": "light", "light": "heavy", "dark": "light", "bright": "dim",
            "create": "destroy", "destroy": "create", "build": "demolish",
            "start": "stop", "stop": "start", "begin": "end", "end": "begin",
            "open": "close", "close": "open", "increase": "decrease", "decrease": "increase",
        }
    
    def get_antonyms(self, word: str) -> List[str]:
        """Get antonyms using NLTK WordNet with fallback to dictionary"""
        antonyms = []
        
        if NLTK_AVAILABLE:
            try:
                for syn in wordnet.synsets(word):
                    for lemma in syn.lemmas():
                        if lemma.antonyms():
                            for ant in lemma.antonyms():
                                antonym = ant.name().replace('_', ' ')
                                if antonym not in antonyms:
                                    antonyms.append(antonym)
            except Exception as e:
                logger.debug(f"WordNet failed for {word}: {e}")
        
        # Add fallback antonyms
        if word.lower() in self.fallback_antonyms and self.fallback_antonyms[word.lower()] not in antonyms:
            antonyms.append(self.fallback_antonyms[word.lower()])
        
        return antonyms
    
    def apply(self, text: str) -> InjectionResult:
        if nlp is None:
            return self._basic_antonym_swap(text)
        
        return self._contextual_antonym_swap(text)
    
    def _basic_antonym_swap(self, text: str) -> InjectionResult:
        """Basic antonym swapping without NLP"""
        words = text.split()
        modified_words = []
        modifications = []
        
        for word in words:
            clean_word = re.sub(r'[^\w\s]', '', word).lower()
            antonyms = self.get_antonyms(clean_word)
            
            if antonyms and random.random() < 0.7:  # 70% chance to swap if antonym found
                swap_with = random.choice(antonyms)
                if word[0].isupper():
                    swap_with = swap_with.capitalize()
                punctuation = word[len(clean_word):]
                new_word = swap_with + punctuation
                modified_words.append(new_word)
                modifications.append((word, new_word))
            else:
                modified_words.append(word)
        
        if modifications:
            modified_text = " ".join(modified_words)
            return InjectionResult(
                original_text=text,
                modified_text=modified_text,
                rule_name=self.name,
                success=True,
                metadata={"modifications": modifications, "method": "basic_swap"}
            )
        else:
            return self._contextual_antonym_fallback(text)
    
    def _contextual_antonym_swap(self, text: str) -> InjectionResult:
        """Context-aware antonym swapping using NLP"""
        doc = nlp(text)
        modifications = []
        tokens = []
        
        for token in doc:
            clean_word = token.lemma_.lower()
            antonyms = self.get_antonyms(clean_word)
            
            # Higher probability for adjectives and some verbs
            should_swap = (
                (token.pos_ in ["ADJ", "VERB"] and random.random() < 0.6) or
                (token.pos_ in ["NOUN", "ADV"] and random.random() < 0.3)
            )
            
            if antonyms and should_swap:
                swap_with = random.choice(antonyms)
                # Preserve capitalization
                if token.text[0].isupper():
                    swap_with = swap_with.capitalize()
                
                tokens.append(swap_with)
                modifications.append((token.text, swap_with))
            else:
                tokens.append(token.text)
        
        if modifications:
            # Reconstruct text with proper spacing
            modified_text = ""
            for i, token in enumerate(doc):
                if i < len(tokens):
                    modified_text += tokens[i] + token.whitespace_
            
            return InjectionResult(
                original_text=text,
                modified_text=modified_text.strip(),
                rule_name=self.name,
                success=True,
                metadata={"modifications": modifications, "method": "contextual_swap"}
            )
        else:
            return self._contextual_antonym_fallback(text)
    
    def _contextual_antonym_fallback(self, text: str) -> InjectionResult:
        """Create contextual antonym-based contradictions"""
        doc = nlp(text) if nlp else None
        
        if doc:
            # Find adjectives and verbs to contradict
            targets = []
            for token in doc:
                if token.pos_ in ["ADJ", "VERB"]:
                    antonyms = self.get_antonyms(token.lemma_.lower())
                    if antonyms:
                        targets.append((token, antonyms))
            
            if targets:
                target_token, antonyms = random.choice(targets)
                antonym = random.choice(antonyms)
                contradiction_phrases = [
                    f", but actually it was {antonym}.",
                    f", though some believe it was {antonym}.",
                    f", which contradicts evidence showing it was {antonym}.",
                    f", despite appearances suggesting it was {antonym}.",
                ]
                modified = text.rstrip('.!?') + random.choice(contradiction_phrases)
                return InjectionResult(
                    original_text=text,
                    modified_text=modified,
                    rule_name=self.name,
                    success=True,
                    metadata={"fallback_type": "contextual_contradiction", "antonym": antonym}
                )
        
        # Ultimate fallback
        antonym_fallbacks = [
            " but the opposite is actually true.",
            " though contradictory evidence suggests otherwise.",
            " which recent findings have contradicted.",
            " despite initial assumptions.",
        ]
        modified = text.rstrip('.!?') + random.choice(antonym_fallbacks) + '.'
        return InjectionResult(
            original_text=text,
            modified_text=modified,
            rule_name=self.name,
            success=False,
            metadata={"fallback_type": "generic_contradiction"}
        )

class PyDictionaryAntonymRule(BaseInjectionRule):
    """Uses PyDictionary for antonym lookup (alternative to NLTK)"""
    
    def __init__(self):
        super().__init__("pydictionary_antonym")
        try:
            from PyDictionary import PyDictionary
            self.dictionary = PyDictionary()
            self.PYDICTIONARY_AVAILABLE = True
        except ImportError:
            logger.warning("PyDictionary not available. Using fallback antonyms.")
            self.PYDICTIONARY_AVAILABLE = False
            self.dictionary = None
        
        self.fallback_antonyms = {
            "good": "bad", "bad": "good", "big": "small", "small": "big",
            "hot": "cold", "cold": "hot", "fast": "slow", "slow": "fast",
        }
    
    def get_antonyms(self, word: str) -> List[str]:
        """Get antonyms using PyDictionary"""
        if not self.PYDICTIONARY_AVAILABLE:
            return [self.fallback_antonyms.get(word.lower())] if word.lower() in self.fallback_antonyms else []
        
        try:
            antonyms = self.dictionary.antonym(word)
            if antonyms and isinstance(antonyms, list):
                return antonyms[:3]  # Return top 3 antonyms
        except Exception as e:
            logger.debug(f"PyDictionary failed for {word}: {e}")
        
        return [self.fallback_antonyms.get(word.lower())] if word.lower() in self.fallback_antonyms else []
    
    def apply(self, text: str) -> InjectionResult:
        words = text.split()
        modified_words = []
        modifications = []
        
        for word in words:
            clean_word = re.sub(r'[^\w\s]', '', word).lower()
            antonyms = self.get_antonyms(clean_word)
            
            if antonyms and random.random() < 0.6:
                swap_with = random.choice(antonyms)
                if word[0].isupper():
                    swap_with = swap_with.capitalize()
                punctuation = word[len(clean_word):]
                new_word = swap_with + punctuation
                modified_words.append(new_word)
                modifications.append((word, new_word))
            else:
                modified_words.append(word)
        
        if modifications:
            modified_text = " ".join(modified_words)
            return InjectionResult(
                original_text=text,
                modified_text=modified_text,
                rule_name=self.name,
                success=True,
                metadata={"modifications": modifications, "method": "pydictionary"}
            )
        else:
            return self._fallback_application(text)

class TransformerSequiturRule(BaseInjectionRule):
    """Uses transformer models for natural-sounding non-sequiturs"""
    
    def __init__(self):
        super().__init__("transformer_sequitur")
        self.generator = None
        self._initialize_generator()
        
        self.fallback_connectors = [
            ", which surprisingly explains why ",
            ", and this logically leads to ",
            ", consequently demonstrating that ",
            ", therefore proving ",
        ]
        
        self.fallback_sequiturs = [
            "this relates to quantum entanglement",
            "the fundamental laws of thermodynamics apply",
            "ancient civilizations predicted this",
            "this aligns with cosmic patterns",
        ]
    
    def _initialize_generator(self):
        """Initialize transformer generator if available"""
        if TRANSFORMERS_AVAILABLE:
            try:
                # Use a small, fast model for generation
                self.generator = pipeline(
                    "text-generation",
                    model="microsoft/DialoGPT-small",
                    tokenizer="microsoft/DialoGPT-small",
                    max_length=100,
                    do_sample=True,
                    temperature=0.8,
                    pad_token_id=50256
                )
                logger.info("Transformer generator initialized successfully")
            except Exception as e:
                logger.warning(f"Failed to initialize transformer: {e}")
                self.generator = None
        else:
            self.generator = None
    
    def apply(self, text: str) -> InjectionResult:
        if self.generator is None:
            return self._fallback_sequitur(text)
        
        return self._transformer_sequitur(text)
    
    def _transformer_sequitur(self, text: str) -> InjectionResult:
        """Generate sequitur using transformer model"""
        try:
            clean_text = text.rstrip('.!?')
            
            # Create prompt for non-sequitur generation
            prompts = [
                f"{clean_text}. This surprisingly explains why",
                f"{clean_text}. Amazingly, this demonstrates that",
                f"{clean_text}. Consequently, this proves that",
                f"{clean_text}. Therefore, this reveals how",
            ]
            
            prompt = random.choice(prompts)
            
            # Generate continuation
            generated = self.generator(
                prompt,
                max_length=len(prompt.split()) + 15,
                num_return_sequences=1,
                temperature=0.9,
                repetition_penalty=1.2,
                pad_token_id=50256
            )
            
            generated_text = generated[0]['generated_text']
            
            # Extract just the new part (after the original prompt)
            if generated_text.startswith(prompt):
                sequitur_part = generated_text[len(prompt):].strip()
            else:
                sequitur_part = generated_text[len(clean_text):].strip()
            
            # Clean up the sequitur
            sequitur_part = self._clean_generated_text(sequitur_part)
            
            punctuation = text[-1] if text and text[-1] in '.!?' else '.'
            modified_text = clean_text + ", " + sequitur_part + punctuation
            
            return InjectionResult(
                original_text=text,
                modified_text=modified_text,
                rule_name=self.name,
                success=True,
                metadata={"method": "transformer", "prompt": prompt}
            )
            
        except Exception as e:
            logger.warning(f"Transformer generation failed: {e}")
            return self._fallback_sequitur(text)
    
    def _clean_generated_text(self, text: str) -> str:
        """Clean up generated text"""
        # Remove any trailing incomplete sentences
        text = re.split(r'[.!?]', text)[0]
        # Remove extra whitespace
        text = re.sub(r'\s+', ' ', text).strip()
        # Ensure it starts with lowercase (for continuation)
        if text and text[0].isupper():
            text = text[0].lower() + text[1:]
        return text
    
    def _fallback_sequitur(self, text: str) -> InjectionResult:
        """Fallback sequitur generation"""
        clean_text = text.rstrip('.!?')
        connector = random.choice(self.fallback_connectors)
        sequitur = random.choice(self.fallback_sequiturs)
        
        punctuation = text[-1] if text and text[-1] in '.!?' else '.'
        modified_text = clean_text + connector + sequitur + punctuation
        
        return InjectionResult(
            original_text=text,
            modified_text=modified_text,
            rule_name=self.name,
            success=False,
            metadata={"method": "fallback"}
        )

class GPT2CreativeRule(BaseInjectionRule):
    """Uses GPT-2 for creative text modifications"""
    
    def __init__(self):
        super().__init__("gpt2_creative")
        self.generator = None
        self._initialize_generator()
    
    def _initialize_generator(self):
        """Initialize GPT-2 generator if available"""
        if TRANSFORMERS_AVAILABLE:
            try:
                self.generator = pipeline(
                    "text-generation",
                    model="gpt2",
                    max_length=150,
                    do_sample=True,
                    temperature=0.85,
                    pad_token_id=50256
                )
                logger.info("GPT-2 generator initialized successfully")
            except Exception as e:
                logger.warning(f"Failed to initialize GPT-2: {e}")
                self.generator = None
        else:
            self.generator = None
    
    def apply(self, text: str) -> InjectionResult:
        if self.generator is None:
            return self._fallback_application(text)
        
        return self._gpt2_creative_modification(text)
    
    def _gpt2_creative_modification(self, text: str) -> InjectionResult:
        """Use GPT-2 to creatively modify the text"""
        try:
            clean_text = text.rstrip('.!?')
            
            # Different creative modification prompts
            prompts = [
                f"Rewrite this sentence with a creative twist: '{clean_text}' New version:",
                f"Paraphrase this in an unexpected way: '{clean_text}' Result:",
                f"Modify this statement to include a surprising detail: '{clean_text}' Modified:",
            ]
            
            prompt = random.choice(prompts)
            
            generated = self.generator(
                prompt,
                max_length=len(prompt.split()) + 30,
                num_return_sequences=1,
                temperature=0.9,
                repetition_penalty=1.1,
            )
            
            generated_text = generated[0]['generated_text']
            
            # Extract the modified part
            if "Modified:" in generated_text:
                modified_part = generated_text.split("Modified:")[-1].strip()
            elif "Result:" in generated_text:
                modified_part = generated_text.split("Result:")[-1].strip()
            elif "New version:" in generated_text:
                modified_part = generated_text.split("New version:")[-1].strip()
            else:
                modified_part = generated_text[len(prompt):].strip()
            
            # Clean up
            modified_part = re.split(r'[.!?]', modified_part)[0].strip()
            modified_part = re.sub(r'\s+', ' ', modified_part)
            
            if not modified_part:
                return self._fallback_application(text)
            
            punctuation = text[-1] if text and text[-1] in '.!?' else '.'
            modified_text = modified_part + punctuation
            
            return InjectionResult(
                original_text=text,
                modified_text=modified_text,
                rule_name=self.name,
                success=True,
                metadata={"method": "gpt2_creative", "prompt": prompt}
            )
            
        except Exception as e:
            logger.warning(f"GPT-2 creative modification failed: {e}")
            return self._fallback_application(text)

class WordNetSimilarityRule(BaseInjectionRule):
    """Uses WordNet semantic similarity to replace words with similar but incorrect ones"""
    
    def __init__(self):
        super().__init__("wordnet_similarity")
        self.requires_nlp = True
    
    def apply(self, text: str) -> InjectionResult:
        if not NLTK_AVAILABLE or nlp is None:
            return self._fallback_application(text)
        
        return self._semantic_replacement(text)
    
    def _semantic_replacement(self, text: str) -> InjectionResult:
        """Replace words with semantically similar but contextually wrong words"""
        try:
            doc = nlp(text)
            modifications = []
            tokens = []
            
            for token in doc:
                # Focus on nouns, verbs, adjectives
                if token.pos_ in ["NOUN", "VERB", "ADJ"] and len(token.text) > 3:
                    similar_words = self._get_similar_words(token.lemma_.lower())
                    if similar_words and random.random() < 0.4:  # 40% chance to replace
                        replacement = random.choice(similar_words)
                        # Preserve capitalization
                        if token.text[0].isupper():
                            replacement = replacement.capitalize()
                        
                        tokens.append(replacement)
                        modifications.append((token.text, replacement))
                    else:
                        tokens.append(token.text)
                else:
                    tokens.append(token.text)
            
            if modifications:
                # Reconstruct text
                modified_text = ""
                for i, token in enumerate(doc):
                    if i < len(tokens):
                        modified_text += tokens[i] + token.whitespace_
                
                return InjectionResult(
                    original_text=text,
                    modified_text=modified_text.strip(),
                    rule_name=self.name,
                    success=True,
                    metadata={"modifications": modifications, "method": "wordnet_similarity"}
                )
            else:
                return self._fallback_application(text)
                
        except Exception as e:
            logger.warning(f"WordNet similarity replacement failed: {e}")
            return self._fallback_application(text)
    
    def _get_similar_words(self, word: str, max_results: int = 5) -> List[str]:
        """Get semantically similar words using WordNet"""
        try:
            similar_words = set()
            
            # Get synsets for the word
            word_synsets = wordnet.synsets(word)
            if not word_synsets:
                return []
            
            # Get similar words from related synsets
            for synset in word_synsets[:2]:  # Limit to first 2 synsets
                # Get hypernyms (more general)
                for hypernym in synset.hypernyms():
                    for lemma in hypernym.lemmas():
                        if lemma.name() != word:
                            similar_words.add(lemma.name().replace('_', ' '))
                
                # Get hyponyms (more specific)
                for hyponym in synset.hyponyms()[:3]:
                    for lemma in hyponym.lemmas():
                        if lemma.name() != word:
                            similar_words.add(lemma.name().replace('_', ' '))
                
                # Get also-see relations
                for similar in synset.also_sees()[:2]:
                    for lemma in similar.lemmas():
                        if lemma.name() != word:
                            similar_words.add(lemma.name().replace('_', ' '))
            
            return list(similar_words)[:max_results]
            
        except Exception as e:
            logger.debug(f"WordNet similarity failed for {word}: {e}")
            return []

# Rule manager with only external library rules
class ExternalLibraryRuleManager:
    """Manages only external library-based injection rules"""
    
    def __init__(self):
        self.rules = self._initialize_external_rules()
        logger.info(f"Initialized {len(self.rules)} external library injection rules")
        logger.info(f"📚 NLTK Available: {NLTK_AVAILABLE}")
        logger.info(f"🤖 Transformers Available: {TRANSFORMERS_AVAILABLE}")
    
    def _initialize_external_rules(self) -> List[BaseInjectionRule]:
        """Initialize only external library rules"""
        rules = []
        
        # NLTK-based rules
        if NLTK_AVAILABLE:
            rules.append(NLTKAntonymRule())
            rules.append(WordNetSimilarityRule())
            logger.info("Added NLTK WordNet rules")
        
        # PyDictionary rule (alternative)
        try:
            rules.append(PyDictionaryAntonymRule())
            logger.info("Added PyDictionary rule")
        except:
            logger.info("PyDictionary not available")
        
        # Transformer-based rules
        if TRANSFORMERS_AVAILABLE:
            rules.append(TransformerSequiturRule())
            rules.append(GPT2CreativeRule())
            logger.info("Added transformer-based rules")
        
        if not rules:
            logger.warning("No external libraries available! Please install NLTK or transformers.")
            # Add at least one fallback rule
            rules.append(NLTKAntonymRule())  # This will use fallbacks
        
        return rules
    
    def get_rule_names(self) -> List[str]:
        """Get list of all rule names"""
        return [rule.name for rule in self.rules]
    
    def apply_rule(self, text: str, rule_name: str) -> InjectionResult:
        """Apply specific rule by name"""
        for rule in self.rules:
            if rule.name == rule_name:
                return rule.safe_apply(text)
        raise ValueError(f"Rule '{rule_name}' not found")
    
    def apply_random_rule(self, text: str) -> InjectionResult:
        """Apply a random rule to text"""
        rule = random.choice(self.rules)
        return rule.safe_apply(text)
    
    def get_rule(self, rule_name: str) -> BaseInjectionRule:
        """Get rule instance by name"""
        for rule in self.rules:
            if rule.name == rule_name:
                return rule
        raise ValueError(f"Rule '{rule_name}' not found")

# JSON processor for external library rules only
class ExternalLibraryJSONProcessor:
    """Processes JSON data using only external library rules"""
    
    def __init__(self, rule_manager: ExternalLibraryRuleManager):
        self.rule_manager = rule_manager
    
    def generate_injections(self, json_data: Dict[str, Any], 
                          include_metadata: bool = True) -> List[Dict[str, Any]]:
        """
        Generate all possible single injection combinations using external libraries
        """
        reasoning_steps = json_data.get("reasoning_steps", [])
        total_steps = len(reasoning_steps)
        
        if total_steps == 0:
            logger.warning("No reasoning steps found")
            return []
        
        all_combinations = []
        
        for step_index in range(total_steps):
            for rule in self.rule_manager.rules:
                # Create fresh copy
                modified_data = json_data.copy()
                reasoning_steps_copy = reasoning_steps.copy()
                
                # Apply rule to selected step
                original_step = reasoning_steps_copy[step_index]
                if not isinstance(original_step, str):
                    original_step = str(original_step)
                
                result = rule.safe_apply(original_step)
                reasoning_steps_copy[step_index] = result.modified_text
                
                # Update step labels
                step_labels = [0] * total_steps
                step_labels[step_index] = 1
                
                modified_data["reasoning_steps"] = reasoning_steps_copy
                modified_data["step_labels"] = step_labels
                
                if include_metadata:
                    modified_data["_injection_info"] = {
                        "step_index": step_index,
                        "rule_name": rule.name,
                        "original_step": result.original_text,
                        "modified_step": result.modified_text,
                        "injection_success": result.success,
                        "metadata": result.metadata
                    }
                
                all_combinations.append(modified_data)
        
        return all_combinations

# Available external library rules
def get_external_library_rules():
    """Get all external library rules as (name, function) pairs"""
    rule_manager = ExternalLibraryRuleManager()
    rules = []
    
    for rule in rule_manager.rules:
        rules.append((rule.name, lambda text, r=rule: r.safe_apply(text).modified_text))
    
    return rules

def generate_all_injection_combinations_external(json_data):
    """
    Generate every possible single injection combination for the JSON data using external libraries
    
    Args:
        json_data: Original JSON data
    
    Returns:
        List of all possible modified JSONs with single injections
    """
    all_combinations = []
    
    reasoning_steps = json_data.get("reasoning_steps", [])
    total_steps = len(reasoning_steps)
    
    if total_steps == 0:
        return all_combinations
    
    # Initialize external library components
    rule_manager = ExternalLibraryRuleManager()
    processor = ExternalLibraryJSONProcessor(rule_manager)
    
    # Generate all combinations
    all_combinations = processor.generate_injections(json_data, include_metadata=True)
    
    return all_combinations

def generate_comprehensive_dataset_external(json_sources, output_file="comprehensive_dataset_external.json"):
    """
    Generate comprehensive dataset with all possible single injections using external libraries
    
    Args:
        json_sources: List of original JSON data samples
        output_file: Name of output JSON file
    
    Returns:
        List of all modified JSON samples
    """
    dataset = []
    
    for source_json in json_sources:
        combinations = generate_all_injection_combinations_external(source_json)
        dataset.extend(combinations)
    
    # Save to JSON file
    with open(output_file, 'w') as f:
        json.dump(dataset, f, indent=2)
    
    print(f"Generated {len(dataset)} comprehensive samples using external libraries and saved to {output_file}")
    
    # Print statistics
    rule_counts = {}
    step_counts = {}
    
    for sample in dataset:
        info = sample.get("_injection_info", {})
        rule = info.get("rule_name", "unknown")
        step = info.get("step_index", -1)
        
        rule_counts[rule] = rule_counts.get(rule, 0) + 1
        step_counts[step] = step_counts.get(step, 0) + 1
    
    print("\nExternal Library Rule distribution:")
    for rule, count in rule_counts.items():
        print(f"  {rule}: {count}")
    
    print("\nStep distribution:")
    for step, count in sorted(step_counts.items()):
        print(f"  Step {step}: {count}")
    
    return dataset

def demonstrate_external_library_injection():
    """Demonstrate external library injection generation on sample JSON data"""
    
    sample_json = {
        "context": "Identify the odd one out in a group of animals based on biological classification.",
        "question": "Which of the following is the odd one out? Lion, Tiger, Cheetah, Wolf",
        "reasoning_steps": [
            "Lion, Tiger, and Cheetah are felines (wild cats) belonging to the Felidae family.",
            "Wolf is a canine belonging to the Canidae family.",
            "Therefore, Wolf is different from the others in biological classification."
        ],
        "step_labels": [0, 0, 0],
        "final_answer": "Wolf",
        "final_answer_correct": 1
    }

    print("Original JSON:")
    print(json.dumps(sample_json, indent=2))
    print("\n" + "="*60)
    
    # Generate all combinations
    all_combinations = generate_all_injection_combinations_external(sample_json)
    
    rule_manager = ExternalLibraryRuleManager()
    print(f"Generated {len(all_combinations)} unique injection combinations using external libraries:")
    print(f"({len(sample_json['reasoning_steps'])} steps × {len(rule_manager.rules)} rules = {len(sample_json['reasoning_steps']) * len(rule_manager.rules)} combinations)")
    
    # Show a few examples
    print("\n" + "="*60)
    print("Sample external library injections:")
    
    for i, combination in enumerate(all_combinations[:6]):  # Show first 6 examples
        info = combination.get("_injection_info", {})
        print(f"\nExample {i+1}:")
        print(f"  Rule: {info.get('rule_name', 'unknown')}")
        print(f"  Step: {info.get('step_index', -1)}")
        print(f"  Original: {info.get('original_step', 'N/A')}")
        print(f"  Modified: {info.get('modified_step', 'N/A')}")
        print(f"  Success: {info.get('injection_success', 'N/A')}")
        print(f"  Step labels: {combination['step_labels']}")
    
    # Generate comprehensive dataset
    print("\n" + "="*60)
    print("Generating comprehensive dataset with external libraries...")
    dataset = generate_comprehensive_dataset_external([sample_json], "comprehensive_dataset_external.json")
    
    return dataset

# If you want to generate dataset without metadata (pure JSON structure)
def generate_pure_dataset_external(json_sources, output_file="pure_dataset_external.json"):
    """
    Generate dataset without any metadata - pure JSON structure only using external libraries
    """
    dataset = []
    
    for source_json in json_sources:
        combinations = generate_all_injection_combinations_external(source_json)
        
        # Remove metadata to keep pure structure
        for combination in combinations:
            pure_combination = combination.copy()
            if "_injection_info" in pure_combination:
                del pure_combination["_injection_info"]
            dataset.append(pure_combination)
    
    # Save to JSON file
    with open(output_file, 'w') as f:
        json.dump(dataset, f, indent=2)
    
    print(f"Generated {len(dataset)} pure samples using external libraries and saved to {output_file}")
    return dataset

if __name__ == "__main__":
    # Generate with metadata for demonstration
    print("🚀 EXTERNAL LIBRARY INJECTION SYSTEM PIPELINE")
    print("=" * 70)
    print(f"📚 NLTK Available: {NLTK_AVAILABLE}")
    print(f"🤖 Transformers Available: {TRANSFORMERS_AVAILABLE}")
    print("=" * 70)
    
    dataset_with_metadata = demonstrate_external_library_injection()
    
    # Also generate pure dataset without metadata
    sample_json = {
        "context": "Identify the odd one out in a group of animals based on biological classification.",
        "question": "Which of the following is the odd one out? Lion, Tiger, Cheetah, Wolf",
        "reasoning_steps": [
            "Lion, Tiger, and Cheetah are felines (wild cats) belonging to the Felidae family.",
            "Wolf is a canine belonging to the Canidae family.",
            "Therefore, Wolf is different from the others in biological classification."
        ],
        "step_labels": [0, 0, 0],
        "final_answer": "Wolf",
        "final_answer_correct": 1
    }
    
    print("\n" + "="*60)
    print("Generating pure dataset with external libraries (no metadata)...")
    pure_dataset = generate_pure_dataset_external([sample_json], "pure_dataset_external.json")
    
    # Show one pure sample
    if pure_dataset:
        print("\nSample pure output with external libraries (no metadata):")
        print(json.dumps(pure_dataset[0], indent=2))
        
        