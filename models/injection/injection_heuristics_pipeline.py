import os
import json
import random
import spacy
from typing import List, Dict, Any
from injection_heuristics import (
    rules,
    generate_all_injection_combinations,
)
from injection_heuristics import generate_all_injection_combinations


class HeuristicInjectionPipeline:
    """
    Pipeline for heuristic hallucination injection.
    Supports 'single' and 'comprehensive' modes.
    """

    def __init__(self):
        print("Initializing Heuristic Injection Pipeline...")
        self.nlp = spacy.load("en_core_web_sm")

    def inject(self, data: dict, mode="single", pure=False):
        reasoning_steps = list(data.get("reasoning_steps", []))
        num_steps = len(reasoning_steps)

        if num_steps == 0:
            return data

        if mode == "single":
            step_index = random.randint(0, num_steps - 1)
            rule_name, rule_func = random.choice(rules)

            modified_steps = reasoning_steps.copy()
            original_step = reasoning_steps[step_index]
            modified_steps[step_index] = rule_func(original_step)

            step_labels = [0] * num_steps

            if modified_steps[step_index] != original_step:
                step_labels[step_index] = 1
            else:
                return data  # Skip if no actual change

            modified_data = data.copy()
            modified_data["reasoning_steps"] = modified_steps
            modified_data["step_labels"] = step_labels
            modified_data["_injection_info"] = {
                "rule": rule_name,
                "step_index": step_index,
                "original": original_step,
                "modified": modified_steps[step_index],
            }

            if pure:
                modified_data.pop("_injection_info", None)
            return modified_data

        elif mode == "comprehensive":
            variants = []
            for step_index in range(num_steps):
                for rule_name, rule_func in rules:
                    modified_steps = reasoning_steps.copy()
                    original_step = reasoning_steps[step_index]
                    modified_steps[step_index] = rule_func(original_step)

                    # ✅ Skip if no actual change
                    if modified_steps[step_index] == original_step:
                        continue

                    step_labels = [0] * num_steps
                    step_labels[step_index] = 1

                    modified_data = data.copy()
                    modified_data["reasoning_steps"] = modified_steps
                    modified_data["step_labels"] = step_labels
                    modified_data["_injection_info"] = {
                        "rule": rule_name,
                        "step_index": step_index,
                        "original": original_step,
                        "modified": modified_steps[step_index],
                    }

                    if pure:
                        modified_data.pop("_injection_info", None)

                    variants.append(modified_data)
            return variants

        else:
            raise ValueError("Invalid mode. Use 'single' or 'comprehensive'.")


# ---------------- CLI ----------------
if __name__ == "__main__":
    import argparse

    parser = argparse.ArgumentParser(
        description="Run heuristic hallucination injection pipeline on JSON data."
    )
    parser.add_argument("--input", required=True, help="Path to input JSON file (list or single object).")
    parser.add_argument("--output", required=True, help="Path to save injected output file.")
    parser.add_argument("--mode", choices=["single", "comprehensive"], default="single", help="Injection mode.")
    parser.add_argument("--pure", action="store_true", help="Remove internal metadata (_injection_info).")

    args = parser.parse_args()

    # Initialize pipeline
    pipeline = HeuristicInjectionPipeline()

    # Load input file
    with open(args.input, "r", encoding="utf-8") as f:
        data = json.load(f)

    # Process
    if isinstance(data, list):
        results = []
        for entry in data:
            injected = pipeline.inject(entry, mode=args.mode, pure=args.pure)
            if isinstance(injected, list):
                results.extend(injected)
            else:
                results.append(injected)
    else:
        injected = pipeline.inject(data, mode=args.mode, pure=args.pure)
        results = injected if isinstance(injected, list) else [injected]

    # Save output
    os.makedirs(os.path.dirname(args.output), exist_ok=True)
    with open(args.output, "w", encoding="utf-8") as f:
        json.dump(results, f, indent=2, ensure_ascii=False)

    print(f"✅ Injection complete. {len(results)} entries saved to {args.output}")
