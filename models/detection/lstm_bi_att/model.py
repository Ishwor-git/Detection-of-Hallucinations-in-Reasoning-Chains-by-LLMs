import torch
import torch.nn as nn
import torch.nn.functional as F

class LSTM_biAttention_HallucinationDetector(nn.Module):
    def __init__(self, embedding_dim, hidden_dim, vocab_size, pretrained_embeddings=None, freeze_embeddings=False):
        super().__init__()

        # Embedding layer
        self.embedding = nn.Embedding(vocab_size, embedding_dim, padding_idx=0)
        if pretrained_embeddings is not None:
            self.embedding.weight.data.copy_(pretrained_embeddings)
            if freeze_embeddings:
                self.embedding.weight.requires_grad = False

        # LSTM encoders
        self.cq_lstm = nn.LSTM(embedding_dim, hidden_dim, batch_first=True, bidirectional=True)
        self.step_lstm = nn.LSTM(embedding_dim, hidden_dim, batch_first=True, bidirectional=True)

        # Attention projection
        self.attn_proj_cq = nn.Linear(hidden_dim*2, hidden_dim*2)
        self.attn_proj_steps = nn.Linear(hidden_dim*2, hidden_dim*2)

        # Step classifier
        self.step_classifier = nn.Linear(hidden_dim*6, 2)  # 4 --> step_repr + attended_context | 2 --> 2 predictions valid or invalid

    def encode(self, x, type):     #type = 0 --> cq  type = 1 --> steps
        emb = self.embedding(x)
        if type == 0:
            _, (h, _) = self.cq_lstm(emb)
        elif type == 1:
            _, (h, _) = self.step_lstm(emb)
        else:
            raise ValueError(f"Unknown type {type} use 0 for cq and 1 for steps")

        return torch.cat([h[-2], h[-1]], dim=-1)
    def attention(self, query, key):
        score = torch.sum(query * key, dim=-1, keepdim=True)
        return key * torch.sigmoid(score)          # learned gating

    def forward(self, cq, steps):
        """
        cq: [B, cq_seq_len]
        steps: [B, num_steps, step_seq_len]
        """
        B, N, L = steps.shape  #B = batch size | N = no of steps in array | L = step sequence length

        # --- Context + Question Encoding ---
        cq_repr = self.encode(cq,0)

        # --- Reasoning Steps Encoding ---
        steps_flat = steps.view(B*N, L) #This is done so the LSTM can process all individual steps across all batches sequentially.
        step_repr = self.encode(steps_flat,1)
        step_repr = step_repr.view(B, N, -1)             # [B, N, hidden*2]

        # --- Attention ---
        outputs = []
        for i in range(N):
            s_i = step_repr[:,i]

            # attention over steps and cq
            cq_attn = self.attention(self.attn_proj_steps(s_i), self.attn_proj_cq(cq_repr))

            # attention between steps
            if i > 0:
                s_prev = step_repr[:, i -1 ]
                step_att = self.attention(self.attn_proj_steps(s_i), self.attn_proj_steps(s_prev))
            else:
                step_att = torch.zeros_like(s_i)

        # Concatenate step_repr + attended context
            combined = torch.cat([s_i, cq_attn, step_att], dim=-1)
            outputs.append(combined)

        outputs = torch.stack(outputs, dim=1)       # [B, N, hidden*6]
        logits = self.step_classifier(outputs)           # [B, N, 2]
        return logits
