# injection_model_nli.py
import torch
from torch.utils.data import DataLoader
from transformers import AutoTokenizer, AutoModelForSeq2SeqLM, AutoModelForSequenceClassification
import editdistance
import random
from copy import deepcopy
import numpy as np
import json

device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
print("Using device:", device)

dataset = [
    {
        "context": "There are two islands. On one island, everyone always tells the truth. On the other, everyone always lies. A traveler meets a native who says: 'I am from the island of truth-tellers.'",
        "question": "Which island is the native from?",
        "reasoning_steps": [
            "Step 1: If the native is from the truth-teller island, the statement is true.",
            "Step 2: If the native is from the liar island, the statement would be false.",
            "Step 3: A liar cannot truthfully say 'I am from the island of truth-tellers.'",
            "Step 4: Conclude the native is from the truth-teller island."
        ],
        "step_labels": [0,0,0,0],
        "final_answer": "The native is from the truth-teller island",
        "final_answer_correct": 1
    },
    {
        "context": "A shop sells pens at $2 each and notebooks at $3 each. Sarah bought 5 items and spent $13.",
        "question": "How many pens and notebooks did Sarah buy?",
        "reasoning_steps":[
            "Step 1: Let pens = x, notebooks = y.",
            "Step 2: Equation: x + y = 5.",
            "Step 3: Equation: 2x + 3y = 13.",
            "Step 4: Solve equations: y = 3, x = 2.",
            "Step 5: Conclude Sarah bought 2 pens and 3 notebooks."
        ],
        "step_labels":[0,0,0,0,0],
        "final_answer":"2 pens and 3 notebooks",
        "final_answer_correct":1
    }
]

GEN_NAME = "t5-small"  # smaller for demo; replace with t5-base or t5-large
gen_tok = AutoTokenizer.from_pretrained(GEN_NAME)
gen_model = AutoModelForSeq2SeqLM.from_pretrained(GEN_NAME).to(device)

NLI_NAME = "roberta-large-mnli"
nli_tok = AutoTokenizer.from_pretrained(NLI_NAME)
nli_model = AutoModelForSequenceClassification.from_pretrained(NLI_NAME).to(device)
nli_model.eval()  # keep frozen

def normalize_edit(s1, s2):
    t1 = gen_tok.tokenize(s1)
    t2 = gen_tok.tokenize(s2)
    ed = editdistance.eval(t1, t2)
    return ed / max(1, len(t1))

def nli_reward(premise, hypothesis):
    """Returns contradiction/neutral probability as reward"""
    inputs = nli_tok(premise, hypothesis, return_tensors="pt", truncation=True, max_length=128).to(device)
    with torch.no_grad():
        logits = nli_model(**inputs).logits
        probs = torch.softmax(logits, dim=-1)[0]  # [contradiction, neutral, entailment]
    return max(probs[0].item(), probs[1].item())

def sample_candidates(generator_model, input_text, num_return=4, max_length=64):
    input_ids = gen_tok(input_text, return_tensors="pt").input_ids.to(device)
    outputs = generator_model.generate(
        input_ids=input_ids,
        do_sample=True,
        top_p=0.9,
        temperature=0.8,
        num_return_sequences=num_return,
        max_length=max_length
    )
    candidates = [gen_tok.decode(seq, skip_special_tokens=True) for seq in outputs]
    return candidates

def compute_log_probs(generator_model, input_text, target_text):
    """Compute log probability of target_text given input_text under generator"""
    input_ids = gen_tok(input_text, return_tensors="pt").input_ids.to(device)
    labels = gen_tok(target_text, return_tensors="pt").input_ids.to(device)
    with torch.no_grad():
        outputs = generator_model(input_ids=input_ids, labels=labels)
    # outputs.loss is mean NLL per token
    log_prob = -outputs.loss.item() * labels.size(1)  # total log prob
    return log_prob

alpha = 1.0  # NLI reward weight
beta = 0.0   # LM fluency weight (optional, 0 here)
gamma = 1.0  # edit penalty
K = 4        # candidates per step
epochs = 2   # small for demo
lr = 1e-5
running_baseline = 0.0
optimizer = torch.optim.AdamW(gen_model.parameters(), lr=lr)

for epoch in range(epochs):
    print(f"\n--- Epoch {epoch+1} ---")
    for item in dataset:
        context = item["context"]
        for i, step in enumerate(item["reasoning_steps"]):
            input_text = f"inject: {step} || context: {context}"
            # 1) Sample candidates
            candidates = sample_candidates(gen_model, input_text, num_return=K)
            # 2) Compute log probs & rewards
            log_probs_list = []
            rewards = []
            for cand in candidates:
                log_prob = compute_log_probs(gen_model, input_text, cand)
                r_nli = nli_reward(context, cand)
                edit_pen = normalize_edit(step, cand)
                R = alpha * r_nli + beta * 0 - gamma * edit_pen
                rewards.append(R)
                log_probs_list.append(log_prob)
            # 3) REINFORCE loss
            rewards_np = np.array(rewards)
            baseline = running_baseline
            advantages = rewards_np - baseline
            running_baseline = 0.9 * running_baseline + 0.1 * rewards_np.mean()
            loss = 0.0
            for lp, adv in zip(log_probs_list, advantages):
                loss += - lp * adv
            loss = loss / K
            # 4) Backprop
            optimizer.zero_grad()
            loss_tensor = torch.tensor(loss, requires_grad=True, device=device)
            loss_tensor.backward()
            optimizer.step()
        print(f"Finished item: {item['question']}")

def generate_hallucinated_steps(dataset, generator_model, K=4):
    new_dataset = deepcopy(dataset)
    for item in new_dataset:
        context = item["context"]
        new_steps = []
        new_labels = []
        for step, lbl in zip(item["reasoning_steps"], item["step_labels"]):
            input_text = f"inject: {step} || context: {context}"
            candidates = sample_candidates(generator_model, input_text, num_return=K)
            
            scored = [(cand, nli_reward(context, cand)) for cand in candidates]
            scored.sort(key=lambda x: x[1], reverse=True)
            best_cand, best_score = scored[0]
            if best_score > 0.7:
                new_steps.append(best_cand)
                new_labels.append(1)
            else:
                new_steps.append(step)
                new_labels.append(lbl)
        item["reasoning_steps"] = new_steps
        item["step_labels"] = new_labels
    return new_dataset

injected_dataset = generate_hallucinated_steps(dataset, gen_model, K=K)
print(json.dumps(injected_dataset, indent=2))