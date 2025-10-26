import torch
import torch.nn as nn

class LSTM_Based_Detector(nn.Module):
    def __init__(self, embedding_dim, hidden_dim, vocab_size, step_label_classes=2):
        super(LSTM_Based_Detector,self).__init__()

        #shared embedding layer between context, questions and steps
        self.embedding = nn.Embedding(vocab_size, embedding_dim)

        #context-question encoder - BiLSTM
        self.context_question_lstm = nn.LSTM(embedding_dim, hidden_dim, batch_first=True, bidirectional=True)

        #reasoning step encoder - BiLSTM
        self.step_lstm = nn.LSTM(embedding_dim,hidden_dim, batch_first=True, bidirectional=True)

        #step classifier -  granular hallucination detector
        self.step_classifier = nn.Linear(hidden_dim * 2, step_label_classes)

        #Individual Reasoning Encoder - BiLSTM
        self.reasoning_lstm = nn.LSTM(hidden_dim *2,hidden_dim, batch_first=True, bidirectional=True)

        #final outcome classifier
        self.final_classifier = nn.Sequential(
            nn.Linear(hidden_dim * 4+ hidden_dim *2, hidden_dim),
            nn.ReLU(),
            nn.Linear(hidden_dim,1),
            nn.Sigmoid()
        )

    def forward(self,context_question_tokens, reasoning_steps_tokens):
         # context_question_tokens: (batch, cq_seq_len)
        # reasoning_steps_tokens: (batch, num_steps, step_seq_len)

        batch_size,num_steps,step_seq_len = reasoning_steps_tokens.size()

        #Embed context_question
        cq_embed = self.embedding(context_question_tokens)
        cq_out,_ = self.context_question_lstm(cq_embed)

        # Pool context_question encoding by mean
        cq_pooled = torch.mean(cq_out, dim=1)

        #reshaping resoaning steps for embedding\
        reasoning_steps_tokens = reasoning_steps_tokens.view(batch_size * num_steps, step_seq_len)
        step_embed = self.embedding(reasoning_steps_tokens)  # (batch*num_steps, step_seq_len, embedding_dim)
        step_out, _ = self.step_lstm(step_embed)  # (batch*num_steps, step_seq_len, 2*hidden_dim)
        # Pool step encoding by mean
        step_pooled = torch.mean(step_out, dim=1)  # (batch*num_steps, 2*hidden_dim)

        # Step label predictions
        step_labels_logits = self.step_classifier(step_pooled)  # (batch*num_steps, classes)

        # Reshape step embeddings back to sequence
        step_pooled = step_pooled.view(batch_size, num_steps, -1)  # (batch, num_steps, 2*hidden_dim)

        # Reasoning sequence encoding
        reasoning_out, _ = self.reasoning_lstm(step_pooled)  # (batch, num_steps, 2*hidden_dim)
        # Pool reasoning sequence by mean
        reasoning_pooled = torch.mean(reasoning_out, dim=1)  # (batch, 2*hidden_dim)

        # Concatenate reasoning and context-question representations
        combined = torch.cat([reasoning_pooled, cq_pooled, step_pooled.mean(dim=1)], dim=1)  # (batch, 4*hidden_dim + 2*hidden_dim)

        # Final answer prediction
        final_answer_prob = self.final_classifier(combined)  # (batch, 1) sigmoid activation

        return step_labels_logits.view(batch_size, num_steps, -1), final_answer_prob.squeeze()
