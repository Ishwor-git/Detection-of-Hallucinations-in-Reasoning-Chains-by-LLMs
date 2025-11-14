import os
import json
import logging
from typing import List, Dict, Any
from models.injection.external_library_injection_model import (
    ExternalLibraryRuleManager,
    ExternalLibraryJSONProcessor,
    generate_pure_dataset_external,
)

# ---------------- Logging ----------------
logging.basicConfig(level=logging.INFO, format="%(levelname)s: %(message)s")
logger = logging.getLogger(__name__)


class ModularInjectionPipeline:
    """
    Modular pipeline for generating reasoning hallucination injections
    using external library–based rules (WordNet, transformers, etc.).
    """

    def __init__(self):
        logger.info("Initializing Modular Injection Pipeline...")
        self.rule_manager = ExternalLibraryRuleManager()
        self.processor = ExternalLibraryJSONProcessor(self.rule_manager)
        logger.info(f"Loaded {len(self.rule_manager.rules)} external injection rules.")

    def process_json(
        self,
        input_path: str,
        output_path: str,
        mode: str = "single",
        pure: bool = False,
    ):
        """
        Process a JSON file (single or list) and save the injected results.
        """
        with open(input_path, "r", encoding="utf-8") as f:
            data = json.load(f)

        if isinstance(data, list):
            dataset = []
            for entry in data:
                injected_samples = self.processor.generate_injections(entry)
                if pure:
                    # remove metadata
                    for sample in injected_samples:
                        sample.pop("_injection_info", None)
                dataset.extend(injected_samples)
        elif isinstance(data, dict):
            injected_samples = self.processor.generate_injections(data)
            if pure:
                for sample in injected_samples:
                    sample.pop("_injection_info", None)
            dataset = injected_samples
        else:
            raise ValueError("Input JSON must be a list or a dictionary.")

        os.makedirs(os.path.dirname(output_path), exist_ok=True)
        with open(output_path, "w", encoding="utf-8") as f:
            json.dump(dataset, f, indent=2, ensure_ascii=False)

        logger.info(f"✅ Injection complete — {len(dataset)} samples saved to {output_path}")

    def generate_comprehensive_dataset(
        self, json_sources: List[Dict[str, Any]], output_file: str, pure: bool = False
    ):
        """
        Generate comprehensive dataset (all possible single injections per step).
        """
        if pure:
            generate_pure_dataset_external(json_sources, output_file)
        else:
            from external_library_injection_model import generate_comprehensive_dataset_external
            generate_comprehensive_dataset_external(json_sources, output_file)


# ---------------- CLI ----------------
if __name__ == "__main__":
    import argparse

    parser = argparse.ArgumentParser(
        description="Run modular injection pipeline using external libraries (WordNet, Transformers, etc.)"
    )
    parser.add_argument("--input", required=True, help="Path to input JSON file (list or single object).")
    parser.add_argument("--output", required=True, help="Path to output JSON file.")
    parser.add_argument(
        "--mode",
        choices=["single", "comprehensive"],
        default="single",
        help="Mode: single = per-step injection; comprehensive = all combinations.",
    )
    parser.add_argument("--pure", action="store_true", help="Remove metadata (_injection_info).")

    args = parser.parse_args()

    pipeline = ModularInjectionPipeline()

    if args.mode == "single":
        pipeline.process_json(args.input, args.output, mode="single", pure=args.pure)
    else:
        # For comprehensive mode, we load and pass data as a list
        with open(args.input, "r", encoding="utf-8") as f:
            data = json.load(f)
        json_sources = data if isinstance(data, list) else [data]
        pipeline.generate_comprehensive_dataset(json_sources, args.output, pure=args.pure)
