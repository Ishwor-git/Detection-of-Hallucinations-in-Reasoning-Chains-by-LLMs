# model.py
import torch
import torch.nn as nn

class LSTM_Based_Detector(nn.Module):
    def __init__(self, embedding_dim, hidden_dim, vocab_size, pretrained_embeddings=None, freeze_embeddings=False):
        super().__init__()

        self.embedding = nn.Embedding(vocab_size, embedding_dim, padding_idx=0)

        if pretrained_embeddings is not None:
            self.embedding.weight.data.copy_(pretrained_embeddings)
            if freeze_embeddings:
                self.embedding.weight.requires_grad = False

        self.lstm = nn.LSTM(embedding_dim, hidden_dim, batch_first=True, bidirectional=True)
        self.step_classifier = nn.Linear(hidden_dim * 2, 2)
        self.final_classifier = nn.Sequential(
            nn.Linear(hidden_dim * 2, hidden_dim),
            nn.ReLU(),
            nn.Linear(hidden_dim, 1),
            nn.Sigmoid()
        )

    def forward(self, cq, steps):
        cq_emb = self.embedding(cq)
        steps_emb = self.embedding(steps)

        _, (cq_hidden, _) = self.lstm(cq_emb)
        _, (steps_hidden, _) = self.lstm(steps_emb)

        combined = torch.cat((cq_hidden[-2], cq_hidden[-1]), dim=-1)
        step_logits = self.step_classifier(steps_emb)
        final_prob = self.final_classifier(combined)

        return step_logits, final_prob
