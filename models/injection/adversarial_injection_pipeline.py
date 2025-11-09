import json
import logging
import os
from typing import Dict, Any, List
from adversarial_advanced import NumberRuleManager, InjectionResult

# Configure logging
logging.basicConfig(level=logging.INFO)
logger = logging.getLogger(__name__)

class NumberInjectionPipeline:
    """
    Pipeline that applies number-based hallucination injections
    while keeping the JSON input-output structure identical.
    """

    def __init__(self):
        self.rule_manager = NumberRuleManager()
        logger.info("NumberInjectionPipeline initialized successfully")

    def process_reasoning_step(self, step_text: str) -> Dict[str, Any]:
        """
        Apply random number injection rule on a reasoning step.
        Returns a dictionary with modified text and hallucination label.
        """
        result: InjectionResult = self.rule_manager.apply_random_rule(step_text)
        hallucinated = 1 if result.success and result.modified_text != step_text else 0

        return {
            "original": step_text,
            "modified": result.modified_text,
            "rule_applied": result.rule_name,
            "hallucinated": hallucinated,
            "metadata": result.metadata or {}
        }

    def process_json_entry(self, data: Dict[str, Any]) -> Dict[str, Any]:
        """
        Process a single JSON entry — maintains structure and only modifies step_labels.
        Expected keys: context, question, reasoning_steps (list), answer
        """
        if "reasoning_steps" not in data or not isinstance(data["reasoning_steps"], list):
            logger.warning("Invalid input format: missing 'reasoning_steps'")
            return data

        modified_steps = []
        step_labels = []

        for step in data["reasoning_steps"]:
            result = self.process_reasoning_step(step)
            modified_steps.append(result["modified"])
            step_labels.append(result["hallucinated"])

        # Keep structure same
        updated_data = {
            "context": data.get("context", ""),
            "question": data.get("question", ""),
            "reasoning_steps": modified_steps,
            "step_labels": step_labels,
            "answer": data.get("answer", "")
        }

        return updated_data

    def run_pipeline(self, input_path: str, output_path: str):
        """
        Run the full number injection pipeline on a JSON file.
        """
        if not os.path.exists(input_path):
            raise FileNotFoundError(f"Input file not found: {input_path}")

        logger.info(f"Loading input JSON: {input_path}")
        with open(input_path, "r", encoding="utf-8") as infile:
            data = json.load(infile)

        # Support both single and list-based JSON
        if isinstance(data, dict):
            output_data = self.process_json_entry(data)
        elif isinstance(data, list):
            output_data = [self.process_json_entry(item) for item in data]
        else:
            raise ValueError("Input JSON must be a dictionary or list")

        logger.info(f"Saving modified output to {output_path}")
        with open(output_path, "w", encoding="utf-8") as outfile:
            json.dump(output_data, outfile, indent=4, ensure_ascii=False)

        logger.info("✅ Number Injection Pipeline completed successfully!")


if __name__ == "__main__":
    input_file = "D:\\Useless_rough\\fusemachines\\Detection-and-Benchmarking-Reasoning-Hallucinations-in-LLMs\\data\\merged_data.json"     # your input file
    output_file = "D:\\Useless_rough\\fusemachines\\Detection-and-Benchmarking-Reasoning-Hallucinations-in-LLMs\\output\\number_injected_output.json"  # output file

    pipeline = NumberInjectionPipeline()
    pipeline.run_pipeline(input_file, output_file)
