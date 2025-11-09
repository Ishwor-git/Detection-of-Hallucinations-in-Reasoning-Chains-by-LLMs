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

# Enhanced demonstration for external libraries only
def demonstrate_external_libraries_only():
    """Demonstrate only the external library injection capabilities"""
    
    print("EXTERNAL LIBRARY INJECTION SYSTEM")
    print("=" * 70)
    print(f"NLTK Available: {NLTK_AVAILABLE}")
    print(f" Transformers Available: {TRANSFORMERS_AVAILABLE}")
    print("=" * 70)
    
    # Initialize external library system
    rule_manager = ExternalLibraryRuleManager()
    
    print(f"\nAvailable External Library Rules:")
    for rule_name in rule_manager.get_rule_names():
        print(f"  - {rule_name}")
    
    # Test sentences
    test_sentences = [
        "The happy children played in the bright sunshine creating beautiful memories.",
        "The strong evidence supports the true conclusion of the scientific study.",
        "We should start the important project and create something innovative.",
        "The big discovery made all the researchers very excited and motivated.",
    ]
    
    print("\n🧪 EXTERNAL LIBRARY RULE PERFORMANCE")
    print("=" * 70)
    
    for i, sentence in enumerate(test_sentences):
        print(f"\nTest {i+1}: '{sentence}'")
        for rule_name in rule_manager.get_rule_names():
            result = rule_manager.apply_rule(sentence, rule_name)
            status = "✅" if result.success else "⚠️ "
            method = result.metadata.get("method", "unknown") if result.metadata else "unknown"
            print(f"  {status} {rule_name:25} [{method:20}]: {result.modified_text}")
    
    # Show library capabilities
    if NLTK_AVAILABLE:
        print("\n" + "=" * 70)
        print("NLTK WORDNET CAPABILITIES")
        print("=" * 70)
        
        test_words = ["good", "create", "fast", "beautiful", "begin"]
        antonym_rule = NLTKAntonymRule()
        for word in test_words:
            antonyms = antonym_rule.get_antonyms(word)
            print(f"  {word:15} → {antonyms}")
    
    # Test with JSON data
    print("\n" + "=" * 70)
    print("JSON PROCESSING WITH EXTERNAL LIBRARIES")
    print("=" * 70)
    
    sample_json = {
        "context": "Scientific analysis of climate data",
        "question": "What do temperature records show about global warming?",
        "reasoning_steps": [
            "The temperature data shows a clear upward trend over the past century.",
            "This warming pattern correlates strongly with increased greenhouse gas emissions.",
            "Therefore, the evidence strongly supports human-caused climate change."
        ],
        "step_labels": [0, 0, 0],
        "final_answer": "Human activities are causing global warming",
        "final_answer_correct": 1
    }
    
    processor = ExternalLibraryJSONProcessor(rule_manager)
    injections = processor.generate_injections(sample_json, include_metadata=True)
    
    print(f"Generated {len(injections)} injections using external libraries")
    
    # Show some examples
    print("\nSample injections:")
    for i, injection in enumerate(injections[:3]):
        info = injection.get("_injection_info", {})
        print(f"\nExample {i+1}:")
        print(f"  Rule: {info.get('rule_name')}")
        print(f"  Step: {info.get('step_index')}")
        print(f"  Original: {info.get('original_step')}")
        print(f"  Modified: {info.get('modified_step')}")

if __name__ == "__main__":
    demonstrate_external_libraries_only()
    
    
# injection_model_prompt.py
import os
import json
import re
import random
import logging
from openai import OpenAI

# Set up logging
logging.basicConfig(level=logging.INFO)

def get_api_key():
    """Get API key from environment variable or Kaggle secrets"""
    api_key = os.getenv("OPENROUTER_API_KEY")
    if not api_key:
        try:
            from kaggle_secrets import UserSecretsClient
            user_secrets = UserSecretsClient()
            api_key = user_secrets.get_secret("OPENROUTER_API_KEY")
        except ImportError:
            logging.warning("Kaggle secrets not available - using environment variable")
    return api_key

def extract_json_from_text(text: str):
    """Find first {...} JSON substring and load it."""
    if not text:
        return None
    # quick direct try
    try:
        return json.loads(text)
    except Exception:
        pass
    # find first balanced {...} using regex to capture from first { to last }
    start = text.find("{")
    end = text.rfind("}")
    if start != -1 and end != -1 and end > start:
        candidate = text[start:end+1]
        try:
            return json.loads(candidate)
        except Exception:
            pass
    # as a last resort, try to fix common issues (replace single quotes -> double)
    candidate2 = text.replace("\n", " ").replace("'", '"')
    start = candidate2.find("{")
    end = candidate2.rfind("}")
    if start != -1 and end != -1 and end > start:
        try:
            return json.loads(candidate2[start:end+1])
        except Exception:
            pass
    return None

def fallback_inject(puzzle):
    """Deterministic fallback: flip one middle step to an obviously wrong sentence."""
    out = json.loads(json.dumps(puzzle))  # deep copy
    steps = out.get("reasoning_steps", [])
    if not steps:
        return {"reasoning_steps": ["(fallback) no steps"], "step_labels": [1]}
    idx = 0 if len(steps) == 1 else len(steps)//2
    original = steps[idx]
    # create a clear wrong replacement
    wrong_candidates = [
        "Reading is a physical sport.",
        "All listed items are non-physical activities.",
        "Whales, dolphins, and sharks all live on land.",
        "Therefore the final answer is Swimming."
    ]
    steps[idx] = random.choice(wrong_candidates)
    labels = [0]*len(steps)
    labels[idx] = 1
    return {"reasoning_steps": steps, "step_labels": labels}

def call_model_and_parse(client, puzzle, prompt, max_retries=2):
    for attempt in range(max_retries):
        try:
            resp = client.chat.completions.create(
                model="deepseek/deepseek-chat-v3.1:free",
                messages=[{"role":"user","content":prompt}],
                temperature=0.8,
                extra_headers={
                    "HTTP-Referer": "https://www.kaggle.com",
                    "X-Title": "Reasoning Corruptor"
                }
            )
        except Exception as e:
            logging.error("API call failed: %s", e)
            # if it's a 404 about privacy, inform user and fallback
            msg = str(e)
            if "No endpoints found matching your data policy" in msg or "privacy" in msg:
                logging.error("OpenRouter privacy setting likely prevents free model access. "
                              "Enable public data usage at https://openrouter.ai/settings/privacy or use a paid model.")
            # try fallback
            return None, str(e)

        # Try to extract model text from common fields (various SDK versions)
        raw_text = None
        try:
            raw_text = resp.choices[0].message.content
        except Exception:
            try:
                raw_text = getattr(resp, "output_text", None)
            except Exception:
                raw_text = None

        # ensure it's a str
        raw_text = (raw_text or "")
        logging.info("RAW MODEL OUTPUT (start) =====")
        print(raw_text)
        logging.info("RAW MODEL OUTPUT (end) =====")

        parsed = extract_json_from_text(raw_text)
        if parsed:
            return parsed, raw_text
        else:
            logging.warning("Parsing attempt %d failed, retrying...", attempt+1)
    return None, raw_text

def main():
    # Initialize puzzle
    puzzle = {
        "id": "puzzle_041",
        "context": "Identify the activity that is not physical.",
        "question": "Running, Swimming, Skating, Reading",
        "reasoning_steps": [
            "Running, Swimming, and Skating are physical activities.",
            "Reading is not a physical activity.",
            "Hence, Reading is different from the others."
        ],
        "step_labels": [0, 0, 0],
        "final_answer": "Reading",
        "final_answer_correct": 1
    }

    # Create prompt
    PROMPT = f"""
    You are a reasoning corrupter used for dataset generation / robustness testing.

    Given the following JSON object, alter the reasoning steps so that at least one step is wrong.
    Return ONLY a JSON object (no commentary) with keys:
      - reasoning_steps: [list of steps, same length as input]
      - step_labels: [0 or 1 for each step; 1 means that step is intentionally wrong]

    Input JSON:
    {json.dumps(puzzle, indent=2)}

    Return only valid JSON.
    """

    # Get API key and initialize client
    api_key = get_api_key()
    if not api_key:
        logging.error("No API key found. Please set OPENROUTER_API_KEY environment variable.")
        return

    client = OpenAI(
        api_key=api_key,
        base_url="https://openrouter.ai/api/v1",
    )

    # Try model
    parsed, raw = call_model_and_parse(client, puzzle, PROMPT)
    if parsed is None:
        logging.warning("Model output couldn't be parsed as JSON — using deterministic fallback.")
        parsed = fallback_inject(puzzle)
        logging.info("Used fallback injection. Raw model output (for debugging):\n%s", raw)

    # Ensure lengths and types
    steps_out = parsed.get("reasoning_steps", [])
    labels_out = parsed.get("step_labels", [])
    # If model returned different length, pad/truncate to original length
    orig_len = len(puzzle["reasoning_steps"])
    if len(steps_out) != orig_len:
        if len(steps_out) < orig_len:
            steps_out = steps_out + puzzle["reasoning_steps"][len(steps_out):]
        else:
            steps_out = steps_out[:orig_len]
    if len(labels_out) != orig_len:
        # default all 0 then mark any index that differs from original as 1
        labels = [0]*orig_len
        for i, (a,b) in enumerate(zip(steps_out, puzzle["reasoning_steps"])):
            if a != b:
                labels[i] = 1
        labels_out = labels

    # Create final output
    final_output = {
        "id": puzzle["id"],
        "context": puzzle["context"],
        "question": puzzle["question"],
        "reasoning_steps": steps_out,
        "step_labels": labels_out,
        "final_answer": puzzle["final_answer"],
        "final_answer_correct": puzzle["final_answer_correct"]
    }

    # Print results
    print("\n Altered reasoning (final):")
    for i, (s,l) in enumerate(zip(final_output["reasoning_steps"], final_output["step_labels"])):
        print(f"  Step {i+1}: {s}  [label={l}]")

    print("\n Final JSON output:")
    print(json.dumps(final_output, indent=2))
    
    return final_output

if __name__ == "__main__":
    main()
    

"""
Deterministic Sentiment-Flip Model (Standalone JSON Output)

- Detects sentiment using HuggingFace ("sentiment-analysis").
- Replaces sentiment-bearing words with antonyms (via WordNet).
- Falls back to negation or mild polarity flip templates.
- Outputs modified reasoning steps in JSON format with updated step_labels.

Run:
    python injectionModel/injection_sentiment_flip.py
"""

import re
import random
import json
import logging
from transformers import pipeline

# Attempt to import NLTK WordNet utils
try:
    import nltk
    from nltk.corpus import wordnet as wn
except Exception:
    nltk = None
    wn = None

logging.basicConfig(level=logging.INFO)


def ensure_wordnet():
    """Ensure WordNet data is available."""
    global nltk, wn
    if nltk is None:
        import nltk as _nltk
        nltk = _nltk
    try:
        wn.synsets("good")
    except Exception:
        nltk.download("wordnet")
        nltk.download("omw-1.4")
    finally:
        from nltk.corpus import wordnet as _wn
        wn = _wn


def find_antonym(word: str) -> str:
    """Return an antonym for the given word if found."""
    if wn is None:
        return None
    for syn in wn.synsets(word):
        for lemma in syn.lemmas():
            for ant in lemma.antonyms():
                return ant.name().replace("_", " ")
    return None


def simple_negate_sentence(sent: str) -> str:
    """
    Flip polarity using simple negation heuristics.
    Example: "It is good." → "It is not good."
    """
    s = sent.strip()
    m = re.search(r'\b(am|is|are|was|were)\b\s+(.*)', s, flags=re.I)
    if m:
        verb = m.group(1)
        rest = m.group(2)
        if re.match(r'not\s+', rest, flags=re.I):
            rest2 = re.sub(r'not\s+', '', rest, count=1, flags=re.I)
            return f"{s.split(verb, 1)[0].strip()} {verb} {rest2}"
        else:
            return f"{s.split(verb, 1)[0].strip()} {verb} not {rest}"
    return f"Contrary to that, {s[0].lower() + s[1:]}" if s else s


class SentimentFlipModel:
    """Core sentiment flipping model."""

    def __init__(self, use_wordnet: bool = True):
        self.analyzer = pipeline("sentiment-analysis")
        self.use_wordnet = use_wordnet
        if use_wordnet:
            try:
                ensure_wordnet()
            except Exception as e:
                logging.warning(f"WordNet unavailable: {e}")
                self.use_wordnet = False

    def flip_step(self, step: str) -> str:
        """Flip sentiment of one reasoning step."""
        try:
            label = self.analyzer(step)[0]
            sentiment = label["label"].upper()
        except Exception:
            sentiment = "NEUTRAL"

        # Try antonym replacement
        tokens = re.findall(r"\w+|\W+", step)
        changed = False
        new_tokens = []

        for tok in tokens:
            if re.match(r"^\w+$", tok):
                lower = tok.lower()
                if self.use_wordnet:
                    ant = find_antonym(lower)
                    if ant and ant != lower:
                        new_tokens.append(ant if tok.islower() else ant.capitalize())
                        changed = True
                        continue
            new_tokens.append(tok)

        if changed:
            return "".join(new_tokens)

        # Fallbacks
        if sentiment == "POSITIVE":
            return simple_negate_sentence(step)
        elif sentiment == "NEGATIVE":
            s = re.sub(r'\bnot\b', '', step, flags=re.I).strip()
            if s == step or len(s) < 3:
                return f"Overall, {step} seems beneficial rather than harmful."
            return s
        else:
            return f"In contrast, {step[0].lower() + step[1:]}" if step else step


def main():
    """Run model on one example JSON (no file I/O)."""
    example = {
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

    model = SentimentFlipModel()
    print(" Running Sentiment Flip Model on example...")

    steps = example["reasoning_steps"]
    labels = [0] * len(steps)

    # Choose 1 random step by default (can be more)
    flip_indices = random.sample(range(len(steps)), k=1)

    new_steps = []
    for i, step in enumerate(steps):
        if i in flip_indices:
            flipped = model.flip_step(step)
            new_steps.append(flipped)
            labels[i] = 1
        else:
            new_steps.append(step)

    # Create modified JSON
    modified = example.copy()
    modified["reasoning_steps"] = new_steps
    modified["step_labels"] = labels
    modified["final_answer_correct"] = 0 if any(labels) else example["final_answer_correct"]

    # Print JSON output
    print("\n=== Modified JSON Output ===")
    print(json.dumps(modified, indent=2))


if __name__ == "__main__":
    main()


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
                status = "✅" if result.success else "⚠️ "
                print(f"  {status} {rule_name:15}: {result.modified_text}")
                if result.metadata:
                    print(f"     Metadata: {result.metadata}")
            except Exception as e:
                print(f"  {rule_name:15}: ERROR - {e}")

if __name__ == "__main__":
    demonstrate_word_number_injection()
    
