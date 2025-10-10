import torch
import torch.nn as nn
import torch.optim as optim
import json
from torch.utils.data import DataLoader
import random
random.seed(42)

from model import LSTM_Based_Detector
from tokenization import build_vocab, ReasoningDataset, collate_fn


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
            loss_final = criterion_final(final_prob, final_label)
            loss = loss_step + loss_final
            loss.backward()
            optimizer.step()
            total_loss += loss.item()
            step_loss += loss_step.item()
            final_loss += loss_final.item()

        print(f"Epoch {epoch+1}/{epochs} | Loss: {total_loss:.4f} | Step Loss: {step_loss:.4f} | Final Loss: {final_loss:.4f}")

def train_test_split(array, test_size = 0.2):
    random.shuffle(array)
    split_ratio = 1 - test_size
    split_index = int(len(array) * split_ratio)
    train_data = array[:split_index]
    test_data = array[split_index:]
    return train_data, test_data

def main(file_path):
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")

    with open(file_path) as f:
        data = json.load(f)

    train_data, test_data = train_test_split(data)

    # with open("test_data.json") as f:
    #     test_data = json.load(f)

    vocab = build_vocab(train_data)
    vocab_size = len(vocab) + 2

    train_dataset = ReasoningDataset(train_data, vocab)
    train_loader = DataLoader(train_dataset, batch_size=16, shuffle=True, collate_fn=collate_fn)

    embedding_dim, hidden_dim = 100, 64
    model = LSTM_Based_Detector(embedding_dim, hidden_dim, vocab_size)
    criterion_step = nn.CrossEntropyLoss()
    criterion_final = nn.BCELoss()
    optimizer = optim.Adam(model.parameters(), lr=0.001)

    train_model(model, train_loader, criterion_step, criterion_final, optimizer, device, epochs=10)

if __name__ == "__main__":
    path = "../../../data/baasic_language/gpt.json"
    main(path)
