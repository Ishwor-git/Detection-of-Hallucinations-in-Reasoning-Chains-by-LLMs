"""
Deterministic Sentiment-Flip Model

- Detects sentiment using HuggingFace ("sentiment-analysis")
- Replaces sentiment-bearing words with antonyms (via WordNet)
- Falls back to negation or polarity flip templates
- Returns modified reasoning steps and step_labels
"""

import re
import random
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
logger = logging.getLogger(__name__)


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
    """Return antonym for given word, if available."""
    if wn is None:
        return None
    for syn in wn.synsets(word):
        for lemma in syn.lemmas():
            for ant in lemma.antonyms():
                return ant.name().replace("_", " ")
    return None


def simple_negate_sentence(sent: str) -> str:
    """Negate a simple declarative sentence."""
    s = sent.strip()
    m = re.search(r'\b(am|is|are|was|were)\b\s+(.*)', s, flags=re.I)
    if m:
        verb, rest = m.group(1), m.group(2)
        if re.match(r'not\s+', rest, flags=re.I):
            rest2 = re.sub(r'not\s+', '', rest, count=1, flags=re.I)
            return f"{s.split(verb, 1)[0].strip()} {verb} {rest2}"
        else:
            return f"{s.split(verb, 1)[0].strip()} {verb} not {rest}"
    return f"Contrary to that, {s[0].lower() + s[1:]}" if s else s


class SentimentFlipModel:
    """Core model class for sentiment flipping."""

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
        """Flip sentiment for a single reasoning step."""
        try:
            label = self.analyzer(step)[0]
            sentiment = label["label"].upper()
        except Exception:
            sentiment = "NEUTRAL"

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
