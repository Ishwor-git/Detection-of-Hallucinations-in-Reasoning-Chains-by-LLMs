# injection_prompt_pipeline.py
import os
import json
import random
import logging
from openai import OpenAI
from copy import deepcopy

API_KEY = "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"
MODEL_NAME = "deepseek/deepseek-chat-v3.1:free"

logging.basicConfig(level=logging.INFO)
logger = logging.getLogger(__name__)


def extract_json_from_text(text: str):
    """Extract JSON object safely from model output."""
    if not text:
        return None
    try:
        return json.loads(text)
    except Exception:
        pass

    start, end = text.find("{"), text.rfind("}")
    if start != -1 and end != -1 and end > start:
        try:
            return json.loads(text[start:end+1])
        except Exception:
            pass

    cleaned = text.replace("\n", " ").replace("'", '"')
    start, end = cleaned.find("{"), cleaned.rfind("}")
    if start != -1 and end != -1 and end > start:
        try:
            return json.loads(cleaned[start:end+1])
        except Exception:
            pass
    return None


def fallback_inject(data: dict):
    """Backup corruption if API fails."""
    out = deepcopy(data)
    steps = out.get("reasoning_steps", [])
    if not steps:
        return data
    idx = random.randint(0, len(steps)-1)
    wrong = [
        "All birds can swim.",
        "Numbers are colors.",
        "Reading is a physical activity.",
        "Sharks live on land."
    ]
    steps[idx] = random.choice(wrong)
    labels = [0]*len(steps)
    labels[idx] = 1
    out["reasoning_steps"] = steps
    out["step_labels"] = labels
    return out


class PromptInjectionPipeline:
    def __init__(self):
        if not API_KEY:
            raise ValueError("Missing API key")
        self.client = OpenAI(api_key=API_KEY, base_url="https://openrouter.ai/api/v1")
        logger.info("Prompt Injection Pipeline initialized.")

    def _call_model_and_parse(self, prompt, max_retries=2):
        for _ in range(max_retries):
            try:
                resp = self.client.chat.completions.create(
                    model=MODEL_NAME,
                    messages=[{"role": "user", "content": prompt}],
                    temperature=0.8,
                )
                text = resp.choices[0].message.content
                parsed = extract_json_from_text(text)
                if parsed:
                    return parsed
            except Exception as e:
                logger.warning(f"Model call failed: {e}")
        return None

    def inject(self, data: dict):
        """Inject hallucination only if reasoning is changed."""
        input_data = deepcopy(data)

        prompt = f"""
        You are a reasoning corrupter.
        Given this JSON, make exactly one reasoning step incorrect.
        Do not add or remove keys.
        Return only JSON with the same structure.

        {json.dumps(input_data, indent=2)}
        """

        parsed = self._call_model_and_parse(prompt)
        if not parsed:
            parsed = fallback_inject(input_data)

        # Align structure
        output_data = deepcopy(input_data)
        output_data["reasoning_steps"] = parsed.get("reasoning_steps", input_data["reasoning_steps"])
        output_data["step_labels"] = parsed.get("step_labels", input_data["step_labels"])

        # Ensure label alignment
        if len(output_data["step_labels"]) != len(output_data["reasoning_steps"]):
            output_data["step_labels"] = [0]*len(output_data["reasoning_steps"])

        # Only return if modified
        if output_data["reasoning_steps"] != input_data["reasoning_steps"]:
            logger.info(f"Modified JSON — added to output")
            return output_data
        else:
            logger.info(f"No modification detected — skipping output")
            return None


if __name__ == "__main__":
    pipeline = PromptInjectionPipeline()

    test_data = {
        "id": "puzzle_041",
        "context": "Identify the activity that is not physical.",
        "question": "Running, Swimming, Skating, Reading",
        "reasoning_steps": [
            "Running, Swimming, and Skating are physical activities.",
            "Reading is not a physical activity.",
            "Hence, Reading is different from the others."
        ],
        "step_labels": [0, 0, 0],
        "final_answer": "Reading",
        "final_answer_correct": 1
    }

    result = pipeline.inject(test_data)
    if result:
        print(json.dumps(result, indent=2))
    else:
        print("✅ Input unchanged — not added to output.")
