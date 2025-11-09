import os
import json
import random
import logging
from copy import deepcopy
from openai import OpenAI

# ---------------- CONFIG ----------------
API_KEY = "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"
MODEL_NAME = "deepseek/deepseek-chat-v3.1:free"

logging.basicConfig(level=logging.INFO, format="%(levelname)s: %(message)s")
logger = logging.getLogger(__name__)


# ---------------- Utility ----------------
def extract_json_from_text(text: str):
    """Extract JSON safely from model response."""
    if not text:
        return None
    try:
        return json.loads(text)
    except Exception:
        pass

    start, end = text.find("{"), text.rfind("}")
    if start != -1 and end != -1 and end > start:
        try:
            return json.loads(text[start:end + 1])
        except Exception:
            pass

    cleaned = text.replace("\n", " ").replace("'", '"')
    start, end = cleaned.find("{"), cleaned.rfind("}")
    if start != -1 and end != -1 and end > start:
        try:
            return json.loads(cleaned[start:end + 1])
        except Exception:
            pass
    return None


def fallback_inject(data: dict):
    """Fallback corruption when API fails."""
    out = deepcopy(data)
    steps = out.get("reasoning_steps", [])
    if not steps:
        return data
    idx = random.randint(0, len(steps) - 1)
    wrong = [
        "All birds can swim.",
        "Numbers are colors.",
        "Reading is a physical activity.",
        "Sharks live on land."
    ]
    steps[idx] = random.choice(wrong)
    labels = [0] * len(steps)
    labels[idx] = 1
    out["reasoning_steps"] = steps
    out["step_labels"] = labels
    return out


# ---------------- Pipeline ----------------
class PromptInjectionPipeline:
    def __init__(self):
        if not API_KEY:
            raise ValueError("Missing API key")
        self.client = OpenAI(api_key=API_KEY, base_url="https://openrouter.ai/api/v1")
        logger.info("Prompt Injection Pipeline initialized using DeepSeek model.")

    def _call_model_and_parse(self, prompt, max_retries=2):
        """Send prompt to model and extract JSON output."""
        for attempt in range(max_retries):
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
                logger.warning(f"Model call failed (attempt {attempt + 1}): {e}")
        return None

    def inject(self, data: dict):
        """Inject hallucination — modify one reasoning step."""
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

        output_data = deepcopy(input_data)
        output_data["reasoning_steps"] = parsed.get("reasoning_steps", input_data["reasoning_steps"])
        output_data["step_labels"] = parsed.get("step_labels", input_data["step_labels"])

        # Align label length
        if len(output_data["step_labels"]) != len(output_data["reasoning_steps"]):
            output_data["step_labels"] = [0] * len(output_data["reasoning_steps"])

        if output_data["reasoning_steps"] != input_data["reasoning_steps"]:
            logger.info("Modified JSON — added to output.")
            return output_data
        else:
            logger.info("No modification detected — skipping output.")
            return None

    def process_json_file(self, input_path: str, output_path: str):
        """Process full JSON file (list or single)."""
        with open(input_path, "r", encoding="utf-8") as f:
            data = json.load(f)

        if isinstance(data, list):
            results = []
            for i, entry in enumerate(data):
                logger.info(f"Processing record {i + 1}/{len(data)}...")
                modified = self.inject(entry)
                if modified:
                    results.append(modified)
        else:
            modified = self.inject(data)
            results = [modified] if modified else []

        os.makedirs(os.path.dirname(output_path), exist_ok=True)
        with open(output_path, "w", encoding="utf-8") as f:
            json.dump(results, f, indent=2, ensure_ascii=False)

        logger.info(f"✅ Injection complete — {len(results)} modified entries saved to {output_path}")


# ---------------- CLI ----------------
if __name__ == "__main__":
    import argparse

    parser = argparse.ArgumentParser(
        description="Run hallucination injection using DeepSeek (via OpenRouter)."
    )
    parser.add_argument("--input", required=True, help="Path to input JSON file.")
    parser.add_argument("--output", required=True, help="Path to save modified JSON.")
    args = parser.parse_args()

    pipeline = PromptInjectionPipeline()
    pipeline.process_json_file(args.input, args.output)
