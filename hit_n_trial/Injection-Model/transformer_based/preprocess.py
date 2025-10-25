import json
import random
import torch
from torch.utils.data import Dataset


def load_pairs(path: str):
    with open(path, "r") as f:
        return json.load(f)


def make_input_text(item, control_mode):
    """
    Constructs model input text from a reasoning puzzle entry.
    It combines context, question, and reasoning steps into a textual format
    the transformer can understand.
    """

    # Extract fields safely
    context = item.get("context", "").strip()
    question = item.get("question", "").strip()

    # Correct reasoning
    corr_data = item.get("correct_reasoning", {})
    corr_steps = corr_data.get("reasoning_steps", [])
    corr_text = " ".join(corr_steps).strip()
    corr_final = corr_data.get("final_answer", "").strip()

    # Create a combined 'correct reasoning' text block
    correct_reasoning = f"{corr_text} Final Answer: {corr_final}".strip()

    # Prepare hallucinated (incorrect) reasoning texts
    hallucinations = item.get("hallucinated_versions", [])
    halluc_texts = []
    for h in hallucinations:
        h_steps = " ".join(h.get("reasoning_steps", []))
        h_final = h.get("final_answer", "")
        h_type = h.get("type", "unknown")
        halluc_texts.append(f"[{h_type.upper()}] {h_steps} Final Answer: {h_final}")

    # Join hallucinations into one combined segment
    hallucinated_reasoning = "\n".join(halluc_texts).strip()

    # Decide mode: injection training vs correction
    if control_mode == "injection":
        # Used when model learns to inject hallucinations into correct reasoning
        return (
            f"Context: {context}\n"
            f"Question: {question}\n"
            f"Correct Reasoning:\n{correct_reasoning}\n\n"
            f"Generate a hallucinated (logically inconsistent) version."
        )
    else:
        # Used when model learns to detect/fix hallucinations
        return (
            f"Context: {context}\n"
            f"Question: {question}\n"
            f"Hallucinated Reasoning:\n{hallucinated_reasoning}\n\n"
            f"Rewrite this reasoning to make it logically consistent."
        )


class HalluPairDataset(Dataset):
    def __init__(self, data, tokenizer, max_input_len=256, max_target_len=128, control_mode="type"):
        self.data = data
        self.tokenizer = tokenizer
        self.max_input_len = max_input_len
        self.max_target_len = max_target_len
        self.control_mode = control_mode

    def __len__(self):
        return len(self.data)

    def __getitem__(self, idx):
        item = self.data[idx]
        input_text = make_input_text(item, self.control_mode)

        # Determine target text depending on control mode
        if self.control_mode == "injection":
            # Generate hallucinated reasoning from correct reasoning
            hallucinated_versions = item.get("hallucinated_versions", [])
            if len(hallucinated_versions) > 0:
                # Take all hallucinations and join them together
                halluc_text = []
                for h in hallucinated_versions:
                    steps = " ".join(h.get("reasoning_steps", []))
                    final = h.get("final_answer", "")
                    h_type = h.get("type", "unknown")
                    halluc_text.append(f"[{h_type.upper()}] {steps} Final Answer: {final}")
                target_text = "\n".join(halluc_text)
            else:
                target_text = "No hallucination available."
        else:
            # Generate corrected reasoning from hallucinated one
            correct = item.get("correct_reasoning", {})
            steps = " ".join(correct.get("reasoning_steps", []))
            final = correct.get("final_answer", "")
            target_text = f"{steps} Final Answer: {final}"

        tokenized = self.tokenizer(
            input_text,
            text_target=target_text,
            truncation=True,
            max_length=self.max_input_len,
            padding="max_length",
            return_tensors="pt",
        )

        return {
            "input_ids": tokenized["input_ids"].squeeze(),
            "attention_mask": tokenized["attention_mask"].squeeze(),
            "labels": tokenized["labels"].squeeze(),
        }



def split_data(examples, train_frac=0.8, seed=42):
    random.seed(seed)
    random.shuffle(examples)
    split = int(len(examples) * train_frac)
    return examples[:split], examples[split:]
