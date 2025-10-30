import torch
import torch.nn as nn
from transformers import AutoModel

class RecursiveHybridModel(nn.Module):
    def __init__(self, model_name="microsoft/deberta-v3-small", hidden_size=768, 
                 lstm_hidden=512, num_classes=2):
        super().__init__()
        self.encoder = AutoModel.from_pretrained(model_name)
        self.hidden_size = hidden_size
        self.lstm = nn.LSTM(hidden_size, lstm_hidden, num_layers=1, 
                           bidirectional=True, batch_first=True)
        self.attn = nn.Linear(lstm_hidden * 2, 1)
        self.classifier = nn.Linear(lstm_hidden * 2, num_classes)
        self.dropout = nn.Dropout(0.1)

    def forward(self, encodings):
        input_ids = encodings["input_ids"]
        attention_mask = encodings["attention_mask"]
        B, S, L = input_ids.shape

        # Flatten batch and steps for transformer
        flat_input_ids = input_ids.view(B * S, L)
        flat_attention = attention_mask.view(B * S, L)

        # Get transformer embeddings
        outputs = self.encoder(input_ids=flat_input_ids, attention_mask=flat_attention)
        cls = outputs.last_hidden_state[:, 0, :]
        step_emb = cls.view(B, S, -1)
        step_emb = self.dropout(step_emb)

        # LSTM processing
        lstm_out, _ = self.lstm(step_emb)
        
        # Attention mechanism
        attn_weights = torch.softmax(self.attn(lstm_out), dim=1)
        context_vec = (attn_weights * lstm_out).sum(dim=1, keepdim=True)
        fused = lstm_out + context_vec

        # Classification
        logits = self.classifier(fused)
        return logits