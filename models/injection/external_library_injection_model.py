# external_library_injection_model.py
import random
import json
import re
import logging
from dataclasses import dataclass
from abc import ABC, abstractmethod
from typing import List, Dict, Any, Optional

# Optional libraries
try:
    import nltk
    from nltk.corpus import wordnet
    nltk.data.find('corpora/wordnet')
    NLTK_AVAILABLE = True
except Exception:
    try:
        import nltk
        nltk.download('wordnet')
        NLTK_AVAILABLE = True
    except Exception:
        NLTK_AVAILABLE = False

try:
    import pronouncing
    PRONOUNCING_AVAILABLE = True
except Exception:
    PRONOUNCING_AVAILABLE = False

# Logging setup
logging.basicConfig(level=logging.INFO)
logger = logging.getLogger(__name__)


@dataclass
class InjectionResult:
    original_text: str
    modified_text: str
    success: bool



class BaseRule(ABC):
    def __init__(self, name: str):
        self.name = name

    @abstractmethod
    def apply(self, text: str) -> InjectionResult:
        pass

    def safe_apply(self, text: str) -> InjectionResult:
        try:
            if not isinstance(text, str) or not text.strip():
                return InjectionResult(text, text, False)
            return self.apply(text)
        except Exception as e:
            logger.exception(f"{self.name} failed: {e}")
            return InjectionResult(text, text, False)



class AntonymRule(BaseRule):
    FALLBACK = {
        "good": "bad", "bad": "good", "hot": "cold", "cold": "hot",
        "true": "false", "false": "true", "increase": "decrease",
        "happy": "sad", "up": "down", "start": "stop"
    }

    def __init__(self):
        super().__init__("antonym")

    def _get_antonyms(self, word: str) -> List[str]:
        antonyms = []
        if NLTK_AVAILABLE:
            for syn in wordnet.synsets(word):
                for lemma in syn.lemmas():
                    for ant in lemma.antonyms():
                        antonyms.append(ant.name().replace('_', ' '))
        if not antonyms and word in self.FALLBACK:
            antonyms = [self.FALLBACK[word]]
        return antonyms

    def apply(self, text: str) -> InjectionResult:
        tokens = text.split()
        for i, word in enumerate(tokens):
            clean = re.sub(r'\W+', '', word).lower()
            ants = self._get_antonyms(clean)
            if ants and random.random() < 0.5:
                replacement = random.choice(ants)
                if word[0].isupper():
                    replacement = replacement.capitalize()
                tokens[i] = replacement
                return InjectionResult(text, " ".join(tokens), True)
        return InjectionResult(text, text, False)



class SynonymRule(BaseRule):
    def __init__(self):
        super().__init__("synonym")

    def _get_synonyms(self, word: str) -> List[str]:
        if not NLTK_AVAILABLE:
            return []
        synonyms = []
        for syn in wordnet.synsets(word):
            for lemma in syn.lemmas():
                name = lemma.name().replace('_', ' ')
                if name.lower() != word.lower():
                    synonyms.append(name)
        return synonyms

    def apply(self, text: str) -> InjectionResult:
        tokens = text.split()
        for i, word in enumerate(tokens):
            clean = re.sub(r'\W+', '', word).lower()
            syns = self._get_synonyms(clean)
            if syns and random.random() < 0.4:
                replacement = random.choice(syns)
                if word[0].isupper():
                    replacement = replacement.capitalize()
                tokens[i] = replacement
                return InjectionResult(text, " ".join(tokens), True)
        return InjectionResult(text, text, False)


# ---------------- Homophone Rule ----------------
class HomophoneRule(BaseRule):
    FALLBACK = {
        "to": ["too", "two"], "too": ["to", "two"], "two": ["to", "too"],
        "there": ["their", "they're"], "their": ["there", "they're"],
        "your": ["you're"], "you're": ["your"]
    }

    def __init__(self):
        super().__init__("homophone")

    def _get_homophones(self, word: str) -> List[str]:
        if PRONOUNCING_AVAILABLE:
            try:
                phones = pronouncing.phones_for_word(word)
                if phones:
                    return [w for w in pronouncing.search(phones[0]) if w.lower() != word.lower()]
            except Exception:
                pass
        return self.FALLBACK.get(word, [])

    def apply(self, text: str) -> InjectionResult:
        tokens = text.split()
        for i, word in enumerate(tokens):
            clean = re.sub(r'\W+', '', word).lower()
            homos = self._get_homophones(clean)
            if homos and random.random() < 0.6:
                replacement = random.choice(homos)
                if word[0].isupper():
                    replacement = replacement.capitalize()
                tokens[i] = replacement
                return InjectionResult(text, " ".join(tokens), True)
        return InjectionResult(text, text, False)


# ---------------- Similar Word Rule ----------------
class SimilarWordRule(BaseRule):
    def __init__(self):
        super().__init__("similar_word")

    def _get_similar(self, word: str) -> List[str]:
        if not NLTK_AVAILABLE:
            return []
        similar = []
        for syn in wordnet.synsets(word)[:2]:
            for lemma in syn.lemmas()[:3]:
                name = lemma.name().replace('_', ' ')
                if name.lower() != word.lower():
                    similar.append(name)
        return similar

    def apply(self, text: str) -> InjectionResult:
        tokens = text.split()
        for i, word in enumerate(tokens):
            clean = re.sub(r'\W+', '', word).lower()
            sims = self._get_similar(clean)
            if sims and random.random() < 0.4:
                replacement = random.choice(sims)
                if word[0].isupper():
                    replacement = replacement.capitalize()
                tokens[i] = replacement
                return InjectionResult(text, " ".join(tokens), True)
        return InjectionResult(text, text, False)


# ---------------- Pipeline Manager ----------------
class WordInjectionPipeline:
    def __init__(self):
        self.rules = [
            AntonymRule(),
            SynonymRule(),
            HomophoneRule(),
            SimilarWordRule(),
        ]

    def generate_injected_json(self, json_data: Dict[str, Any]) -> Dict[str, Any]:
        """
        Input and output have the same structure.
        Only reasoning_steps and step_labels are modified.
        """
        reasoning_steps = json_data.get("reasoning_steps", [])
        if not isinstance(reasoning_steps, list):
            return json_data

        modified_steps = []
        step_labels = []

        for step in reasoning_steps:
            modified_text = step
            label = 0

            for rule in self.rules:
                result = rule.safe_apply(step)
                if result.success and result.modified_text != step:
                    modified_text = result.modified_text
                    label = 1
                    break  # only one rule per step

            modified_steps.append(modified_text)
            step_labels.append(label)

        # return same-structured JSON
        return {
            "context": json_data.get("context", ""),
            "question": json_data.get("question", ""),
            "reasoning_steps": modified_steps,
            "step_labels": step_labels,
            "final_answer": json_data.get("final_answer", ""),
            "final_answer_correct": json_data.get("final_answer_correct", 1)
        }


# ---------------- Example usage ----------------
if __name__ == "__main__":
    sample = {
        "context": "Climate change analysis",
        "question": "What is the trend in global temperature?",
        "reasoning_steps": [
            "The average global temperature has increased over the last century.",
            "Human activities have contributed to greenhouse gas emissions.",
            "This correlation supports the theory of global warming."
        ],
        "step_labels": [0, 0, 0],
        "final_answer": "The planet is warming due to human activities.",
        "final_answer_correct": 1
    }

    pipeline = WordInjectionPipeline()
    output = pipeline.generate_injected_json(sample)

    print(json.dumps(output, indent=2))
