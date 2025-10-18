import torch
from transformers import AutoTokenizer, AutoModelForSeq2SeqLM
import json
from typing import List, Dict


class HallucinationInjector:
    def __init__(self, model_path: str, max_length: int = 512, device: str = None):
        self.device = device or ("cuda" if torch.cuda.is_available() else "cpu")
        self.tokenizer = AutoTokenizer.from_pretrained(model_path)
        self.model = AutoModelForSeq2SeqLM.from_pretrained(model_path).to(self.device)
        self.max_length = max_length

    def build_input_text(self, example: Dict) -> str:
        """
        Converts structured reasoning input into a text format suitable for the model.
        """
        reasoning_text = " ".join(example["reasoning_steps"])
        input_text = (
            f"Context: {example['context']}\n"
            f"Question: {example['question']}\n"
            f"Reasoning: {reasoning_text}\n"
            f"Final Answer: {example['final_answer']}\n"
            "Generate multiple hallucinated reasoning versions introducing "
            "logical inconsistencies like contradiction, circular reasoning, "
            "wrong assumption, out-of-context reference, or reversal of causality."
        )
        return input_text

    def generate_hallucinations(self, example: Dict, num_return_sequences: int = 5, temperature: float = 0.9) -> List[str]:
        """
        Generates hallucinated reasoning texts using the model.
        """
        input_text = self.build_input_text(example)
        inputs = self.tokenizer(
            input_text,
            return_tensors="pt",
            truncation=True,
            padding="max_length",
            max_length=self.max_length
        ).to(self.device)

        outputs = self.model.generate(
            **inputs,
            max_length=self.max_length,
            num_return_sequences=num_return_sequences,
            do_sample=True,
            top_k=50,
            top_p=0.95,
            temperature=temperature
        )

        return [self.tokenizer.decode(o, skip_special_tokens=True) for o in outputs]

    def format_output(self, example: Dict, hallucinations: List[str]) -> Dict:
        """
        Combines input and generated hallucinations into a structured JSON-like format.
        """
        formatted = {
            "context": example["context"],
            "question": example["question"],
            "correct_reasoning": {
                "reasoning_steps": example["reasoning_steps"],
                "step_labels": example["step_labels"],
                "final_answer": example["final_answer"],
                "final_answer_correct": example["final_answer_correct"],
            },
            "hallucinated_versions": []
        }

        for i, text in enumerate(hallucinations):
            formatted["hallucinated_versions"].append({
                "type": f"generated_type_{i+1}",
                "reasoning_steps": [line.strip() for line in text.split(". ") if line.strip()],
                "step_labels": [1] * len(text.split(". ")),
                "final_answer": "Generated output",
                "final_answer_correct": 0
            })

        return formatted


def main():
    # Example structured input
    example = {
        "context": "A and B are knights and knaves. Knights always tell the truth and knaves always lie. A says 'B is a knave.' B says 'A is a knave.'",
        "question": "What are A and B?",
        "reasoning_steps": [
            "Assume A is a knight.",
            "If A is a knight, A's statement 'B is a knave' is true.",
            "so B is a knave.",
            "If B is a knave, B's statement 'A is a knave' must be false.",
            "B's statement is false, meaning 'A is a knight' is true.",
            "This is consistent with the initial assumption that A is a knight.",
            "Therefore, A is a knight and B is a knave."
        ],
        "step_labels": [0, 0, 0, 0, 0, 0, 0],
        "final_answer": "A is a knight and B is a knave",
        "final_answer_correct": 1
    }

    model_path = "./__model__"  # path to your fine-tuned model
    injector = HallucinationInjector(model_path)

    hallucinations = injector.generate_hallucinations(example, num_return_sequences=5)
    structured_output = injector.format_output(example, hallucinations)

    print(json.dumps(structured_output, indent=2, ensure_ascii=False))


if __name__ == "__main__":
    main()
