from sklearn.metrics import accuracy_score
import torch
import torch.optim as optim
from torch.utils.data import DataLoader
import torch.nn as nn
import json

from models.detection.NLI_aggrigate.tokenization import NLIStepDataset, collate_fn, build_vocab, UNK_IDX, PAD_IDX
from models.detection.NLI_aggrigate.model import NLIModel

def load_data(path):
    with open(path, "r", encoding="utf-8") as f:
        return json.load(f)


def train_epoch_step(model, dataloader, criterion, optimizer, device):
    model.train()
    total_loss = 0
    all_preds = []
    all_labels = []

    for premise, hypothesis, labels, _ in dataloader:
        premise, hypothesis, labels = premise.to(device), hypothesis.to(device), labels.to(device)
        optimizer.zero_grad()
        output = model(premise, hypothesis)
        loss = criterion(output, labels)
        loss.backward()
        optimizer.step()
        total_loss += loss.item()
        preds = output.argmax(dim=1).cpu().tolist()
        all_preds.extend(preds)
        all_labels.extend(labels.cpu().tolist()) #.cpu -> transfers memory from gpu to cpu as cuda tensors cannot be converted to list
    acc = accuracy_score(all_labels, all_preds)
    return total_loss / len(dataloader), acc

def evaluate_step(model, dataloader, criterion, device):
    model.eval()
    total_loss = 0
    all_preds = []
    all_labels = []
    with torch.no_grad():
        for premise, hypothesis, labels, _ in dataloader:
            premise, hypothesis, labels = premise.to(device), hypothesis.to(device), labels.to(device)
            output = model(premise, hypothesis)
            loss = criterion(output, labels)
            total_loss += loss.item()
            preds = output.argmax(dim=1).cpu().tolist()
            all_preds.extend(preds)
            all_labels.extend(labels.cpu().tolist())
    acc = accuracy_score(all_labels, all_preds)
    return total_loss / len(dataloader), acc


def main_training_loop(train_data, test_data, vocab_path, save_path, epochs = 10):
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")

    #loading data
    #building vocab
    vocab = build_vocab(train_data)
    vocab_size = len(vocab) + 2  # plus PAD and UNK
    vocab_cp = vocab.copy()
    print(f"Vocab size: {vocab_size}")
    vocab_cp["<PAD>"] = PAD_IDX
    vocab_cp["<UNK>"] = UNK_IDX
    with open(vocab_path, "w") as f:
        json.dump(vocab_cp, f)

    #preparing dataset
    train_dataset = NLIStepDataset(train_data, vocab)
    test_dataset = NLIStepDataset(test_data, vocab)


    #preparing data loader
    train_loader = DataLoader(train_dataset, batch_size=32, shuffle=True, collate_fn=collate_fn)
    test_loader = DataLoader(test_dataset, batch_size=32, shuffle=False, collate_fn=collate_fn)

    #NLI model for granular detection
    step_model = NLIModel(vocab_size).to(device)
    step_criterion = nn.NLLLoss()
    step_optimizer = optim.Adam(step_model.parameters(), lr=0.001)

    print("Training step level NLI model")
    for epoch in range(1, epochs+1):
        train_loss, train_acc = train_epoch_step(step_model, train_loader, step_criterion, step_optimizer, device)
        print(f"[Step NLI] Epoch {epoch}: Train Loss {train_loss:.4f}, Train Acc {train_acc:.4f}")

    print("\n### Final Evaluation of Global Classifier ###")

    print("\n### Final Evaluation of Seep NLI Classifier ###")
    step_test_loss, step_test_acc =  evaluate_step(step_model, test_loader, step_criterion, device)
    print(f"[Step NLI Model] Test Loss {step_test_loss:.4f}, Test Acc {step_test_acc:.4f}")
    torch.save(step_model.state_dict(), save_path)
    print(f"Model saved to {save_path}")
