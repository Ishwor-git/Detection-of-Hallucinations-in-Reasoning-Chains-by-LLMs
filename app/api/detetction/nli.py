from fastapi import APIRouter

import json
from pydantic import BaseModel
import torch
import torch.nn.functional as F

from models.detection.NLI_aggrigate.model import NLIModel
from config import VOCAB_PATH, MODEL_SAVE_PATH

nli_router = APIRouter(prefix="/nli", tags=["nli"])

class InferenceInput(BaseModel):
    context: str
    question: str
    reasoning_steps: list[str]

device = torch.device("cuda" if torch.cuda.is_available() else "cpu")

with open(VOCAB_PATH / "nli.json") as f:
    vocab = json.load(f)
word2idx = {w: i for i, w in enumerate(vocab)}

def tokenize(sentence, max_len=50):
    tokens = sentence.lower().split()
    ids = [word2idx.get(tok, 1) for tok in tokens[:max_len]]  # 1 → OOV
    ids += [0] * (max_len - len(ids))
    return torch.tensor(ids, dtype=torch.long)

embedding_dim, hidden_dim = 100, 64
vocab_size = len(vocab)

model = NLIModel(vocab_size, embedding_dim, hidden_dim )
model.load_state_dict(torch.load(MODEL_SAVE_PATH / "nli/model.pt", map_location=device))
model.to(device)
model.eval()

@nli_router.post("/predict")
def predict(input_data:InferenceInput):
    context = input_data.context
    question = input_data.question
    steps = input_data.reasoning_steps
    results = []
    results.append({
            "step": steps[0],
            "prediction": "consistent",
            "confidence": 1
        })

    for i in range(len(steps) - 1):
        premise = steps[i]
        hypothesis = steps[i + 1]

        premise_tensor = tokenize(premise).unsqueeze(0).to(device)
        hypothesis_tensor = tokenize(hypothesis).unsqueeze(0).to(device)

        with torch.no_grad():
            logits = model(premise_tensor, hypothesis_tensor)
            probs = F.softmax(logits, dim=-1)
            pred = torch.argmax(probs, dim=-1).item()
            confidence = probs[0, pred].item()
            results.append({
            "step": steps[i + 1],
            "prediction": "consistent" if pred == 0 else "inconsistent",
            "confidence": round(confidence, 4)
        })
    return {
        "context": context,
        "question": question,
        "results": results
    }
