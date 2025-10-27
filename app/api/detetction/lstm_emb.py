from fastapi import APIRouter

from pydantic import BaseModel
import torch
import torch.nn.functional as F
from model import ConsistencyAwareDetector
import json

lstm_emb_router = APIRouter(prefix="/lstm_emb", tags=["lstm_emb"])
class InferenceInput(BaseModel):
    context: str
    question: str
    reasoning_steps: list[str]
