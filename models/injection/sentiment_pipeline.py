"""
Sentiment Flip Injection Pipeline (Unified Output + CLI Ready)

- Takes a single JSON file (list or single object)
- Uses SentimentFlipModel to modify reasoning steps
- Keeps JSON structure identical
- Writes all modified samples into one output JSON file
"""

import os
import json
import random
import logging
from copy import deepcopy
from typing import List, Optional
from models.injection.sentiment_flip_ import SentimentFlipModel  # ← make sure this file exists

logging.basicConfig(level=logging.INFO, format="%(levelname)s: %(message)s")
logger = logging.getLogger(__name__)


def _as_str_list(steps: List) -> List[str]:
    """Ensure all reasoning steps are strings."""
    out = []
    for s in steps:
        if isinstance(s, str):
            out.append(s)
        else:
            try:
                out.append(json.dumps(s, ensure_ascii=False))
            except Exception:
                out.append(str(s))
    return out


def _normalized_labels(n: int, labels: Optional[List[int]]) -> List[int]:
    """Return labels list of length n (zeros if missing/mismatched)."""
    if not isinstance(labels, list) or len(labels) != n:
        return [0] * n
    return [1 if int(x) == 1 else 0 for x in labels]


class SentimentFlipPipeline:
    def __init__(self, input_path: str, output_path: str):
        self.input_path = input_path
        self.output_path = output_path
        self.model = SentimentFlipModel()

    def process_entry(self, data: dict) -> Optional[dict]:
        """Process a single JSON object (flip one reasoning step)."""
        original = deepcopy(data)
        steps = _as_str_list(list(original.get("reasoning_steps", [])))
        n = len(steps)
        if n == 0:
            return None

        labels = _normalized_labels(n, original.get("step_labels"))
        indices = list(range(n))
        random.shuffle(indices)

        new_steps = steps[:]
        new_labels = labels[:]
        changed = False

        # Try different indices to ensure a real change
        for idx in indices:
            flipped = self.model.flip_step(steps[idx])
            if not isinstance(flipped, str):
                flipped = str(flipped)
            if flipped != steps[idx]:
                new_steps[idx] = flipped
                new_labels = _normalized_labels(n, original.get("step_labels"))
                new_labels[idx] = 1
                changed = True
                break

        if not changed:
            return None

        modified = deepcopy(original)
        modified["reasoning_steps"] = new_steps
        modified["step_labels"] = new_labels
        modified["final_answer_correct"] = 0
        return modified

    def run(self):
        """Run pipeline for one large JSON file."""
        try:
            with open(self.input_path, "r", encoding="utf-8") as f:
                data = json.load(f)
        except Exception as e:
            logger.error(f"Failed to read input file: {e}")
            return

        logger.info(f"Processing input file: {self.input_path}")

        results = []
        if isinstance(data, list):
            total = len(data)
            for i, entry in enumerate(data, 1):
                logger.info(f"Processing record {i}/{total}...")
                modified = self.process_entry(entry)
                if modified:
                    results.append(modified)
        elif isinstance(data, dict):
            modified = self.process_entry(data)
            if modified:
                results.append(modified)
        else:
            logger.error("Input JSON must be a list or a dictionary.")
            return

        os.makedirs(os.path.dirname(self.output_path), exist_ok=True)
        with open(self.output_path, "w", encoding="utf-8") as f:
            json.dump(results, f, indent=2, ensure_ascii=False)

        logger.info(f"Injection complete — {len(results)} modified entries saved to {self.output_path}")
        if not results:
            logger.warning(" No reasoning was changed in any entry.")


# ---------------- CLI ----------------
if __name__ == "__main__":
    import argparse

    parser = argparse.ArgumentParser(
        description="Run Sentiment Flip Injection Pipeline (creates one combined output JSON)."
    )
    parser.add_argument("--input", required=True, help="Path to input JSON file (list or single).")
    parser.add_argument("--output", required=True, help="Path to output JSON file (all results combined).")

    args = parser.parse_args()

    pipeline = SentimentFlipPipeline(args.input, args.output)
    pipeline.run()

