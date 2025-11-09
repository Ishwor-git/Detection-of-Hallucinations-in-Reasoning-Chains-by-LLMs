"""
Sentiment Flip Injection Pipeline

- Loads JSON files from input directory
- Uses SentimentFlipModel to modify reasoning steps
- Ensures identical structure in output JSONs
- Writes only modified JSONs to output directory
"""

import os
import json
import random
import logging
from copy import deepcopy
from sentiment_flip_ import SentimentFlipModel  # ← import model

logging.basicConfig(level=logging.INFO)
logger = logging.getLogger(__name__)


class SentimentFlipPipeline:
    def __init__(self, input_dir: str, output_dir: str):
        self.input_dir = input_dir
        self.output_dir = output_dir
        os.makedirs(output_dir, exist_ok=True)
        self.model = SentimentFlipModel()

    def process_file(self, filepath: str):
        """Process one JSON file."""
        try:
            with open(filepath, "r", encoding="utf-8") as f:
                data = json.load(f)
        except Exception as e:
            logger.error(f"Failed to read {filepath}: {e}")
            return

        original = deepcopy(data)
        steps = original.get("reasoning_steps", [])
        if not steps:
            return

        flip_index = random.choice(range(len(steps)))
        new_steps = []
        new_labels = deepcopy(original.get("step_labels", [0] * len(steps)))

        for i, step in enumerate(steps):
            if i == flip_index:
                flipped = self.model.flip_step(step)
                new_steps.append(flipped)
                new_labels[i] = 1
            else:
                new_steps.append(step)

        modified = deepcopy(original)
        modified["reasoning_steps"] = new_steps
        modified["step_labels"] = new_labels
        modified["final_answer_correct"] = 0 if any(new_labels) else original.get("final_answer_correct", 1)

        # Only save if reasoning changed
        if modified["reasoning_steps"] != original["reasoning_steps"]:
            output_path = os.path.join(self.output_dir, os.path.basename(filepath))
            with open(output_path, "w", encoding="utf-8") as f:
                json.dump(modified, f, indent=2, ensure_ascii=False)
            logger.info(f"✅ Modified JSON saved: {output_path}")
        else:
            logger.info(f"⚪ No change detected in {filepath}, skipping.")

    def run(self):
        """Run pipeline for all JSON files in directory."""
        files = [f for f in os.listdir(self.input_dir) if f.endswith(".json")]
        if not files:
            logger.warning(f"No JSON files found in {self.input_dir}")
            return
        logger.info(f"Processing {len(files)} files from {self.input_dir} ...")

        modified_count = 0
        for file in files:
            before = len(os.listdir(self.output_dir))
            self.process_file(os.path.join(self.input_dir, file))
            after = len(os.listdir(self.output_dir))
            if after > before:
                modified_count += 1

        logger.info(f"✅ Completed. Modified {modified_count}/{len(files)} files.")


if __name__ == "__main__":
    input_folder = "input_jsons"
    output_folder = "output_jsons"
    os.makedirs(input_folder, exist_ok=True)
    os.makedirs(output_folder, exist_ok=True)

    pipeline = SentimentFlipPipeline(input_folder, output_folder)
    pipeline.run()
