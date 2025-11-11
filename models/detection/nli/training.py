import torch
import numpy as np
import torch.optim as optim
from torch.utils.data import DataLoader
from sklearn.metrics import precision_score, recall_score, f1_score, roc_auc_score, confusion_matrix
import torch.nn as nn
import json
import pathlib
from models.detection.nli.tokenization import NLIStepDataset, collate_fn, build_vocab, UNK_IDX, PAD_IDX
from models.detection.nli.model import NLIModel
from models.common.utils import load_data,check_data_integrity,save_model_outcome, load_checkpoint, save_checkpoint, delete_checkpoint, setup_logging, train_test_split
from config import MODEL_SAVE_PATH, VOCAB_PATH
from sklearn.metrics import accuracy_score, precision_recall_fscore_support, classification_report
def train_epoch_step(model, dataloader, criterion, optimizer, device):
    model.train()
    total_loss = 0
    for premise, hypothesis, labels in dataloader:
        premise, hypothesis, labels = premise.to(device), hypothesis.to(device), labels.to(device)
        optimizer.zero_grad()
        output = model(premise, hypothesis)
        loss = criterion(output, labels)
        loss.backward()
        optimizer.step()
        total_loss += loss.item()
    return total_loss
def evaluate_model(model, dataloader, device, log):
    model.eval()
    all_labels = []
    all_preds = []
    all_probs = []

    with torch.no_grad():
        for premise, hypothesis, labels in dataloader:
            premise, hypothesis, labels = premise.to(device), hypothesis.to(device), labels.to(device)

            # Forward pass: get log probabilities
            log_probs = model(premise, hypothesis)
            probs = torch.exp(log_probs)                          # Convert to probabilities

            preds = probs.argmax(dim=1)                           # Class predictions

            all_preds.extend(preds.cpu().tolist())
            all_labels.extend(labels.cpu().tolist())
            all_probs.extend(probs.cpu().numpy())

    # Convert to NumPy arrays
    labels_np = np.array(all_labels)
    preds_np = np.array(all_preds)
    probs_np = np.array(all_probs)

    if len(labels_np) == 0:
        log.info("Evaluation stopped: no samples.")
        return 0

    # --- Accuracy ---
    accuracy = np.mean(labels_np == preds_np)

    # Positive class (hallucination label assumed to be the highest label value)
    positive_label = np.max(labels_np)

    # --- Precision, Recall, F1 ---
    try:
        precision = precision_score(labels_np, preds_np, pos_label=positive_label, average='binary', zero_division=0)
        recall = recall_score(labels_np, preds_np, pos_label=positive_label, average='binary', zero_division=0)
        f1 = f1_score(labels_np, preds_np, pos_label=positive_label, average='binary', zero_division=0)
    except ValueError:
        precision = precision_score(labels_np, preds_np, average='macro', zero_division=0)
        recall = recall_score(labels_np, preds_np, average='macro', zero_division=0)
        f1 = f1_score(labels_np, preds_np, average='macro', zero_division=0)

    # --- AUC-ROC ---
    # Use probability of positive class only
    positive_probs = probs_np[:, positive_label]
    try:
        auc_roc = roc_auc_score(labels_np, positive_probs)
    except:
        auc_roc = 0.0

    # --- Confusion Matrix ---
    cm = confusion_matrix(labels_np, preds_np)

    # Logging
    log.info("-" * 40)
    log.info(f"Accuracy: {accuracy:.4f}")
    log.info(f"Precision: {precision:.4f}")
    log.info(f"Recall: {recall:.4f}")
    log.info(f"F1-Score: {f1:.4f}")
    log.info(f"AUC-ROC: {auc_roc:.4f}")
    log.info(f"Confusion Matrix:\n{cm}")
    log.info("-" * 40)

    return accuracy, precision, recall, f1, auc_roc




def main_training_loop(data, vocab_path, save_path, cache_path, log, emb_dim = 100, hid_dim = 128, epoch = 10):
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    # device = torch.device("cpu")

    #loading data
    train_data, test_data = train_test_split(data)
    #building vocab
    vocab = build_vocab(train_data)
    vocab_size = len(vocab) + 2  # plus PAD and UNK
    vocab_cp = vocab.copy()
    print(f"Vocab size: {len(vocab)}")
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
    model = NLIModel(vocab_size, embedding_dim=emb_dim, hidden_dim=hid_dim).to(device)
    criterion = nn.NLLLoss()
    optimizer = optim.Adam(model.parameters(), lr=0.001)

    start_epoch, total_loss = load_checkpoint(model,optimizer,cache_path, device, log)
    epochs = epoch
    log.info("Training step level NLI model")
    for epoch in range(start_epoch, epochs):
        train_loss = train_epoch_step(model, train_loader, criterion, optimizer, device)
        log.info(f"[Step NLI] Epoch {epoch}: Train Loss {train_loss:.4f}")
        total_loss.append(train_loss)
        save_checkpoint(model,optimizer,epoch,total_loss, cache_path)
    torch.save(model.state_dict(), save_path)
    log.info("---------------------------------------------------")
    log.info("\n### Final Evaluation of Seep NLI Classifier ###")
    accuracy, precision, recall, f1, auc_roc = evaluate_model(model, test_loader, device, log)

    outcome = {
        "total_loss":total_loss,
        "test_results":{
            "acc":accuracy,
            "prec":precision,
            "rec":recall,
            "f1":f1,
            "auc_roc":auc_roc
        }
    }
    log.info("---------------------------------------------------")
    save_model_outcome(cache_path.parent/"outcome.json",outcome, log)
    log.info(f"Training complete. Model saved to {save_path}")
    delete_checkpoint(cache_path, log)



if __name__ == "__main__":
    ROOT = pathlib.Path(__file__).resolve().parent

    LOG = setup_logging(log_file=ROOT / "training_output.log")
    LOG.info("Initiating training ... ")

    # injection_save_path = MODEL_SAVE_PATH / "injected_data/heuristics.json"
    # data_path = "data/injected_data/output/merge_output.json"
    # data_path = "data/test_data/test_data.json"
    data_path = "data/injected_data/output/filtered.json"


    model_save_path = MODEL_SAVE_PATH / "nli/model.pt"
    model_save_path.parent.mkdir(parents=True, exist_ok=True)

    cache_path = ROOT / "__model__/model.pt"
    cache_path.parent.mkdir(parents=True, exist_ok=True)

    vocab_path = VOCAB_PATH / "nli.json"
    data = load_data(data_path)
    data = check_data_integrity(data)

    main_training_loop(data,vocab_path,model_save_path,cache_path, LOG, emb_dim=100, hid_dim=128, epoch=40)
