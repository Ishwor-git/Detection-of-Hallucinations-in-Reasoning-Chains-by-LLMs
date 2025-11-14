import os
import json
import logging
from typing import List, Dict, Any
from models.injection.external_library_injection_model import WordInjectionPipeline

# ---------------- Logging ----------------
logging.basicConfig(level=logging.INFO, format="%(levelname)s: %(message)s")
logger = logging.getLogger(__name__)


# ---------------- Utility Functions ----------------
def load_json_file(path: str) -> Dict[str, Any]:
    """Safely load a JSON file."""
    with open(path, "r", encoding="utf-8") as f:
        return json.load(f)


def save_json_file(data: Dict[str, Any], path: str):
    """Write JSON file (UTF-8, pretty print)."""
    with open(path, "w", encoding="utf-8") as f:
        json.dump(data, f, indent=2, ensure_ascii=False)


def list_json_files(input_path: str) -> List[str]:
    """Return list of .json or .jsonl files."""
    if os.path.isfile(input_path):
        return [input_path]
    elif os.path.isdir(input_path):
        return [
            os.path.join(input_path, f)
            for f in os.listdir(input_path)
            if f.lower().endswith(".json") or f.lower().endswith(".jsonl")
        ]
    else:
        raise FileNotFoundError(f"Input path not found: {input_path}")


# ---------------- Main Pipeline ----------------
class ExternalLibraryInjectionPipeline:
    def __init__(self, input_path: str, output_dir: str):
        self.input_path = input_path
        self.output_dir = output_dir
        self.model = WordInjectionPipeline()
        os.makedirs(output_dir, exist_ok=True)

    def _has_changed(self, original, modified) -> bool:
        """Check if JSON content changed (works for dicts or lists)."""
        if isinstance(original, list) and isinstance(modified, list):
            if len(original) != len(modified):
                return True
            for o, m in zip(original, modified):
                if (
                    isinstance(o, dict)
                    and isinstance(m, dict)
                    and o.get("reasoning_steps") != m.get("reasoning_steps")
                ):
                    return True
            return False
        elif isinstance(original, dict) and isinstance(modified, dict):
            return original.get("reasoning_steps") != modified.get("reasoning_steps")
        else:
            return True

    def process_json(self, file_path: str):
        """Process a .json file (single object or list)."""
        data = load_json_file(file_path)

        if isinstance(data, list):  # Handle list of JSON objects
            injected_list = []
            for item in data:
                if not isinstance(item, dict):
                    logger.warning(f"Skipping non-dict entry in {file_path}")
                    continue
                injected = self.model.generate_injected_json(item)
                injected_list.append(injected)
            injected = injected_list
        else:
            injected = self.model.generate_injected_json(data)

        if not self._has_changed(data, injected):
            logger.info(f"No changes detected in {file_path} — skipping output.")
            return False

        output_path = os.path.join(self.output_dir, os.path.basename(file_path))
        save_json_file(injected, output_path)
        logger.info(f"Modified JSON saved to {output_path}")
        return True

    def process_jsonl(self, file_path: str):
        """Process a .jsonl file (multiple JSON lines)."""
        changed_lines = []
        with open(file_path, "r", encoding="utf-8") as fin:
            for line in fin:
                if not line.strip():
                    continue
                try:
                    data = json.loads(line)
                    injected = self.model.generate_injected_json(data)
                    if self._has_changed(data, injected):
                        changed_lines.append(json.dumps(injected, ensure_ascii=False))
                except Exception as e:
                    logger.warning(f"Error processing line in {file_path}: {e}")

        if not changed_lines:
            logger.info(f"No changes detected in {file_path} — skipping output.")
            return False

        output_path = os.path.join(self.output_dir, os.path.basename(file_path))
        with open(output_path, "w", encoding="utf-8") as fout:
            fout.write("\n".join(changed_lines))
        logger.info(f"Modified JSONL saved to {output_path}")
        return True

    def run(self):
        """Run the pipeline on input files."""
        input_files = list_json_files(self.input_path)
        logger.info(f"Found {len(input_files)} file(s) to process.")

        total_changed = 0
        for file_path in input_files:
            if file_path.endswith(".jsonl"):
                if self.process_jsonl(file_path):
                    total_changed += 1
            else:
                if self.process_json(file_path):
                    total_changed += 1

        logger.info(f"Pipeline complete — {total_changed} modified file(s) saved.")


# ---------------- CLI ----------------
if __name__ == "__main__":
    import argparse

    parser = argparse.ArgumentParser(
        description="Generate hallucinated reasoning variants using external library injection."
    )
    parser.add_argument("--input", required=True, help="Path to JSON file or directory.")
    parser.add_argument("--output", required=True, help="Directory to store modified files.")

    args = parser.parse_args()

    pipeline = ExternalLibraryInjectionPipeline(args.input, args.output)
    pipeline.run()
