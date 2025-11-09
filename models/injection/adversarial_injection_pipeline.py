# number_injection_pipeline.py

import json
import random
import logging
from typing import List, Dict, Any, Optional
from modular_injection_model import NumberRuleManager, InjectionResult

# Configure logging
logging.basicConfig(level=logging.INFO)
logger = logging.getLogger(__name__)


class NumberInjectionPipeline:
    """
    Pipeline that orchestrates number-based injection across multiple rules.
    Supports:
      - Single sentence injection
      - Batch injection (list or JSON)
      - Random or targeted rule selection
      - Logging and structured export
    """

    def __init__(self, seed: Optional[int] = None):
        """
        Initialize pipeline with reproducible randomness.
        """
        if seed is not None:
            random.seed(seed)
            logger.info(f"Random seed set to {seed}")

        self.rule_manager = NumberRuleManager()
        self.available_rules = self.rule_manager.get_rule_names()
        logger.info(f"Pipeline initialized with rules: {self.available_rules}")

    def inject_single(self, text: str, rule_name: Optional[str] = None) -> InjectionResult:
        """
        Apply a single or random injection rule to text.
        """
        if not text or not isinstance(text, str):
            raise ValueError("Input must be a non-empty string")

        if rule_name:
            if rule_name not in self.available_rules:
                raise ValueError(f"Rule '{rule_name}' not available. Use one of {self.available_rules}")
            result = self.rule_manager.apply_rule(text, rule_name)
        else:
            result = self.rule_manager.apply_random_rule(text)

        logger.info(f"Applied rule '{result.rule_name}' -> Success: {result.success}")
        return result

    def inject_batch(
        self,
        texts: List[str],
        rule_name: Optional[str] = None,
        shuffle_rules: bool = True
    ) -> List[InjectionResult]:
        """
        Apply injections to a batch of texts.
        Optionally shuffle rules for variety.
        """
        results = []
        for text in texts:
            chosen_rule = rule_name or random.choice(self.available_rules)
            if shuffle_rules and not rule_name:
                chosen_rule = random.choice(self.available_rules)

            logger.debug(f"Injecting '{text}' with rule '{chosen_rule}'")
            result = self.inject_single(text, chosen_rule)
            results.append(result)

        return results

    def inject_json(
        self,
        json_path: str,
        text_key: str = "text",
        output_path: Optional[str] = None,
        rule_name: Optional[str] = None
    ) -> List[Dict[str, Any]]:
        """
        Apply injections to all text entries in a JSON file.
        Each entry must contain a field specified by `text_key`.
        """
        with open(json_path, "r", encoding="utf-8") as f:
            data = json.load(f)

        if not isinstance(data, list):
            raise ValueError("JSON must contain a list of objects.")

        results_json = []
        for entry in data:
            text = entry.get(text_key, "")
            if not text:
                continue

            result = self.inject_single(text, rule_name)
            entry["modified_text"] = result.modified_text
            entry["rule_applied"] = result.rule_name
            entry["success"] = result.success
            entry["metadata"] = result.metadata
            results_json.append(entry)

        if output_path:
            with open(output_path, "w", encoding="utf-8") as f:
                json.dump(results_json, f, indent=2, ensure_ascii=False)
            logger.info(f"Saved injection results to {output_path}")

        return results_json

    def summarize_results(self, results: List[InjectionResult]) -> Dict[str, Any]:
        """
        Summarize results (useful for reporting or dataset analysis).
        """
        total = len(results)
        success_count = sum(r.success for r in results)
        by_rule = {}

        for r in results:
            if r.rule_name not in by_rule:
                by_rule[r.rule_name] = {"count": 0, "success": 0}
            by_rule[r.rule_name]["count"] += 1
            if r.success:
                by_rule[r.rule_name]["success"] += 1

        return {
            "total_texts": total,
            "successful": success_count,
            "success_rate": round(success_count / total * 100, 2) if total > 0 else 0,
            "by_rule": by_rule
        }
