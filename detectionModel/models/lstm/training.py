from model import LSTM_Based_Detector
from tokenization import build_vocab, ReasoningDataset, collate_fn

import torch
import torch.nn as nn
import torch.optim as optim
import json
from torch.utils.data import DataLoader
import random
random.seed(42)

def load_data(path):
    with open(path, "r", encoding="utf-8") as f:
        return json.load(f)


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

def evaluate_model(model, test_loader, criterion_step, criterion_final, device):
    model.eval()
    total_loss, total_step_loss, total_final_loss = 0, 0, 0
    correct_steps, total_steps = 0, 0
    correct_final, total_final = 0, 0

    with torch.no_grad():
        for cq, steps, step_labels, final_label in test_loader:
            cq, steps, step_labels, final_label = cq.to(device), steps.to(device), step_labels.to(device), final_label.to(device)
            step_logits, final_prob = model(cq, steps)

            # Losses
            loss_step = criterion_step(step_logits.view(-1, step_logits.shape[-1]), step_labels.view(-1))
            loss_final = criterion_final(final_prob, final_label)
            loss = loss_step + loss_final
            total_loss += loss.item()
            total_step_loss += loss_step.item()
            total_final_loss += loss_final.item()

            # Step accuracy
            step_preds = step_logits.argmax(dim=-1)
            correct_steps += (step_preds == step_labels).sum().item()
            total_steps += step_labels.numel()

            # Final label accuracy
            final_preds = (final_prob > 0.5).float()
            correct_final += (final_preds == final_label).sum().item()
            total_final += final_label.numel()

    avg_loss = total_loss / len(test_loader)
    step_acc = correct_steps / total_steps if total_steps else 0
    final_acc = correct_final / total_final if total_final else 0

    print("\nEvaluation Results:")
    print(f"Avg Loss: {avg_loss:.4f} | Step Loss: {total_step_loss/len(test_loader):.4f} | Final Loss: {total_final_loss/len(test_loader):.4f}")
    print(f"Step Accuracy: {step_acc*100:.2f}% | Final Accuracy: {final_acc*100:.2f}%")
    return avg_loss, step_acc, final_acc

def train_test_split(array, test_size = 0.2):
    random.shuffle(array)
    split_ratio = 1 - test_size
    split_index = int(len(array) * split_ratio)
    train_data = array[:split_index]
    test_data = array[split_index:]
    return train_data, test_data

def main(train_data, test_data):
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")

    vocab = build_vocab(train_data)
    vocab_size = len(vocab) + 2

    train_dataset = ReasoningDataset(train_data, vocab)
    train_loader = DataLoader(train_dataset, batch_size=16, shuffle=True, collate_fn=collate_fn)

    test_dataset = ReasoningDataset(test_data, vocab)
    test_loader = DataLoader(test_dataset, batch_size=16, shuffle=True, collate_fn=collate_fn)

    embedding_dim, hidden_dim = 100, 64
    model = LSTM_Based_Detector(embedding_dim, hidden_dim, vocab_size)
    criterion_step = nn.CrossEntropyLoss()
    criterion_final = nn.BCELoss()
    optimizer = optim.Adam(model.parameters(), lr=0.001)

    train_model(model, train_loader, criterion_step, criterion_final, optimizer, device, epochs=10)

    evaluate_model(model, test_loader, criterion_step, criterion_final, device)

if __name__ == "__main__":
    train_file = ["../../../data/basic_language/gpt.json","../../../data/basic_language/gpt1.json"]
    test_file = "../../../data/basic_language/test.json"
    train_data = []
    for file in train_file:
        train_data += load_data(file)
    test_data = load_data(test_file)
    main(train_data, test_data)
