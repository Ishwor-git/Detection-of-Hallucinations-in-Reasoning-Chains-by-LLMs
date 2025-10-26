# train_glove.py
import torch
import torch.nn as nn
import torch.optim as optim
from torch.utils.data import DataLoader
import numpy as np
import json
import random
from models.detection.lstm_with_embedding.model import LSTM_Based_Detector
from models.detection.lstm_with_embedding.tokenization import build_vocab, ReasoningDataset, collate_fn

random.seed(42)

# GloVe Loading Function

def load_glove_embeddings(glove_path, vocab, embedding_dim=100):
    print(f"Loading GloVe embeddings from {glove_path}...")
    embeddings_index = {}
    with open(glove_path, "r", encoding="utf8") as f:
        for line in f:
            values = line.split()
            word = values[0]
            vector = np.asarray(values[1:], dtype="float32")
            embeddings_index[word] = vector

    embedding_matrix = np.zeros((len(vocab) + 2, embedding_dim))
    oov_count = 0

    for word, idx in vocab.items():
        if word in embeddings_index:
            embedding_matrix[idx] = embeddings_index[word]
        else:
            embedding_matrix[idx] = np.random.normal(scale=0.6, size=(embedding_dim,))
            oov_count += 1

    print(f"Loaded embeddings for {len(vocab) - oov_count} words, {oov_count} OOV.")
    return torch.tensor(embedding_matrix, dtype=torch.float32)

# Training Helpers

def train_model(model, train_loader, criterion_step, criterion_final, optimizer, device, epochs=10):
    model.to(device)
    for epoch in range(epochs):
        model.train()
        total_loss, step_loss, final_loss = 0, 0, 0
        for cq, steps, step_labels, final_label in train_loader:
            cq, steps, step_labels, final_label = cq.to(device), steps.to(device), step_labels.to(device), final_label.to(device)
            optimizer.zero_grad()
            step_logits, final_prob = model(cq, steps)
            loss_step = criterion_step(step_logits.view(-1, step_logits.shape[-1]), step_labels.view(-1))
            final_prob = final_prob.view(-1)        # ensures shape [B]
            final_label = final_label.view(-1).float()
            loss_final = criterion_final(final_prob, final_label)
            loss = loss_step + loss_final
            loss.backward()
            optimizer.step()
            total_loss += loss.item()
            step_loss += loss_step.item()
            final_loss += loss_final.item()
            # print("step_logits:", step_logits.shape)
            # print("step_labels:", step_labels.shape)
            # print("After view:", step_logits.view(-1, step_logits.shape[-1]).shape, step_labels.view(-1).shape)

        print(f"Epoch {epoch+1}/{epochs} | Total: {total_loss:.4f} | Step: {step_loss:.4f} | Final: {final_loss:.4f}")

def train_test_split(array, test_size=0.2):
    random.shuffle(array)
    split_index = int(len(array) * (1 - test_size))
    return array[:split_index], array[split_index:]


# Main Function

def main_training_loop(data, glove_path, save_path):
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")

    train_data, test_data = train_test_split(data)
    vocab = build_vocab(train_data)
    embedding_dim = 100
    pretrained_embeddings = load_glove_embeddings(glove_path, vocab, embedding_dim)

    train_dataset = ReasoningDataset(train_data, vocab)
    train_loader = DataLoader(train_dataset, batch_size=16, shuffle=True, collate_fn=collate_fn)

    hidden_dim = 64
    model = LSTM_Based_Detector(
        embedding_dim=embedding_dim,
        hidden_dim=hidden_dim,
        vocab_size=len(vocab) + 2,
        pretrained_embeddings=pretrained_embeddings,
        freeze_embeddings=False  # You can freeze if you want static GloVe
    )

    criterion_step = nn.CrossEntropyLoss()
    criterion_final = nn.BCELoss()
    optimizer = optim.Adam(model.parameters(), lr=0.001)

    train_model(model, train_loader, criterion_step, criterion_final, optimizer, device, epochs=10)

    torch.save(model.state_dict(), f"./{save_path}model.pt")
    print("Training complete. Model saved as model.pt")

if __name__ == "__main__":
    data_path = "../../../data/merged_data.json"
    glove_path = "./GloVe/glove.6B.100d.txt"
    save_path = "./mlruns"
    main_training_loop(data_path, glove_path, save_path)
