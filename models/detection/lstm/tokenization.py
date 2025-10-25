from collections import Counter
import re
from torch.utils.data import Dataset
import torch

PAD_IDX = 0
UNK_IDX = 1


def tokenize(text):
    return re.findall(r"\b\w+\b", text.lower())

def build_vocab(data, min_freq=1):
    counter = Counter()
    for item in data:
        counter.update(tokenize(item["context"]))
        counter.update(tokenize(item["question"]))
        for step in item["reasoning_steps"]:
            counter.update(tokenize(step))
    return {word: idx + 2 for idx, (word, freq) in enumerate(counter.items()) if freq >= min_freq}

class ReasoningDataset(Dataset):
    def __init__(self, data, vocab):
        self.data = data
        self.vocab = vocab

    def text_to_ids(self, text):
        return [self.vocab.get(w, UNK_IDX) for w in tokenize(text)]

    def __len__(self):
        return len(self.data)

    def __getitem__(self, idx):
        item = self.data[idx]
        context_question = self.text_to_ids(item["context"] + " " + item["question"])
        reasoning_steps = [self.text_to_ids(step) for step in item["reasoning_steps"]]
        step_labels = torch.tensor(item["step_labels"], dtype=torch.long)
        final_label = torch.tensor(item["final_answer_correct"], dtype=torch.float)
        return torch.tensor(context_question), reasoning_steps, step_labels, final_label

def collate_fn(batch):
    context_questions, reasoning_steps_list, step_labels_list, final_labels = zip(*batch)

    # Pad context-question sequences
    cq_lengths = [len(cq) for cq in context_questions]
    max_cq_len = max(cq_lengths)
    cq_padded = torch.zeros(len(context_questions), max_cq_len, dtype=torch.long)
    for i, cq in enumerate(context_questions):
        cq_padded[i, :len(cq)] = cq

    # Pad reasoning steps
    max_steps = max(len(rs) for rs in reasoning_steps_list)
    max_step_len = max(len(step) for rs in reasoning_steps_list for step in rs)

    rs_padded = torch.zeros(len(reasoning_steps_list), max_steps, max_step_len, dtype=torch.long)

    for i, steps in enumerate(reasoning_steps_list):
        for j, step in enumerate(steps):
            rs_padded[i, j, :len(step)] = torch.tensor(step)

    step_labels_padded = torch.zeros(len(step_labels_list), max_steps, dtype=torch.long)
    for i, labels in enumerate(step_labels_list):
        step_labels_padded[i, :len(labels)] = labels

    return cq_padded, rs_padded, step_labels_padded, torch.tensor(final_labels)
