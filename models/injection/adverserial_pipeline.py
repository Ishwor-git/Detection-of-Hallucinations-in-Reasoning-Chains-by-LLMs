import os
import json
import random
import copy
from typing import List, Dict, Any, Union
from models.injection.adverserial import AdversarialInjector


class AdversarialInjectionPipeline:
    """
    Pipeline wrapper for the AdversarialInjector.
    Provides a simple, model-like interface so your API/Streamlit can call:
        pipeline = AdversarialInjectionPipeline()
        out = pipeline.inject(data, mode="single", strategy="random", max_edits=1)
    """

    def __init__(self):
        print("Initializing Adversarial Injection Pipeline...")
        self.injector = AdversarialInjector()

    def inject(
        self,
        data: Dict[str, Any],
        mode: str = "single",
        strategy: str = "random",
        max_edits: int = 1,
        num_variants: int = 5,
        pure: bool = False
    ) -> Union[Dict[str, Any], List[Dict[str, Any]]]:
        """Apply adversarial injection to input JSON-like data."""
        if not isinstance(data, dict):
            raise ValueError("`data` must be a dictionary.")

        if mode not in ("single", "comprehensive"):
            raise ValueError("mode must be 'single' or 'comprehensive'")

        if mode == "single":
            working = copy.deepcopy(data)
            modified = self.injector.apply_to_json_reasoning(
                json_data=working,
                strategy=strategy,
                max_edits_per_step=max_edits
            )
            if pure:
                self._strip_metadata(modified)
            return modified

        variants: List[Dict[str, Any]] = []
        for i in range(max(1, num_variants)):
            working = copy.deepcopy(data)
            chosen_strategy = random.choice(
                ["random", "numbers_first", "operations_first", strategy]
            )
            chosen_max_edits = max(1, min(3, int(max_edits if isinstance(max_edits, int) else 1)))
            modified = self.injector.apply_to_json_reasoning(
                json_data=working,
                strategy=chosen_strategy,
                max_edits_per_step=chosen_max_edits
            )
            if pure:
                self._strip_metadata(modified)
            variants.append(modified)

        return variants

    def inject_json_file(
        self,
        input_path: str,
        output_path: str,
        mode: str = "single",
        strategy: str = "random",
        max_edits: int = 1,
        num_variants: int = 5,
        pure: bool = False
    ) -> None:
        """Run injection on a .json file (list or single object)."""
        with open(input_path, "r", encoding="utf-8") as f:
            data = json.load(f)

        # Determine if list or single JSON
        if isinstance(data, list):
            results = []
            for entry in data:
                if not isinstance(entry, dict):
                    continue
                injected = self.inject(entry, mode, strategy, max_edits, num_variants, pure)
                if isinstance(injected, list):
                    results.extend(injected)
                else:
                    results.append(injected)
        else:
            injected = self.inject(data, mode, strategy, max_edits, num_variants, pure)
            results = injected if isinstance(injected, list) else [injected]

        os.makedirs(os.path.dirname(output_path), exist_ok=True)
        with open(output_path, "w", encoding="utf-8") as f:
            json.dump(results, f, indent=2, ensure_ascii=False)

        print(f"Adversarially injected file saved to: {output_path}")
        print(f"Total entries written: {len(results)}")

    @staticmethod
    def _strip_metadata(d: Dict[str, Any]) -> None:
        """Remove metadata keys to produce a 'pure' sample."""
        for k in [
            "original_step",
            "modified_step",
            "hallucination_injected",
            "edit_type",
            "impact_score",
        ]:
            d.pop(k, None)

    def generate_dataset(
        self,
        json_sources: List[Dict[str, Any]],
        num_samples: int = 200,
        max_edits_range: tuple = (1, 2),
        output_file: str = None
    ) -> List[Dict[str, Any]]:
        """Generate adversarial samples from source JSONs."""
        from random import randint, choice
        import json as _json

        dataset = []
        for _ in range(num_samples):
            source = copy.deepcopy(choice(json_sources))
            strategy = choice(["random", "numbers_first", "operations_first"])
            max_edits = randint(max_edits_range[0], max_edits_range[1])
            modified = self.injector.apply_to_json_reasoning(
                json_data=source,
                strategy=strategy,
                max_edits_per_step=max_edits
            )
            dataset.append(modified)

        if output_file:
            with open(output_file, "w", encoding="utf-8") as f:
                _json.dump(dataset, f, indent=2, ensure_ascii=False)
            print(f"Saved dataset to {output_file}")

        return dataset


# ---------------- CLI ----------------
if __name__ == "__main__":
    import argparse

    parser = argparse.ArgumentParser(
        description="Run adversarial reasoning-step injection pipeline on JSON data."
    )
    parser.add_argument("--input", required=True, help="Path to input JSON file (list or single object).")
    parser.add_argument("--output", required=True, help="Path to output JSON file.")
    parser.add_argument("--mode", default="single", choices=["single", "comprehensive"], help="Injection mode.")
    parser.add_argument("--strategy", default="random", choices=["random", "numbers_first", "operations_first"], help="Injection strategy.")
    parser.add_argument("--max_edits", type=int, default=1, help="Maximum edits per reasoning step.")
    parser.add_argument("--num_variants", type=int, default=5, help="Number of variants for comprehensive mode.")
    parser.add_argument("--pure", action="store_true", help="Remove internal metadata from outputs.")

    args = parser.parse_args()

    pipeline = AdversarialInjectionPipeline()
    pipeline.inject_json_file(
        input_path=args.input,
        output_path=args.output,
        mode=args.mode,
        strategy=args.strategy,
        max_edits=args.max_edits,
        num_variants=args.num_variants,
        pure=args.pure,
    )

