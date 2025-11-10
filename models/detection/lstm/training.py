# train_glove.py
import os
import pathlib
import torch
import torch.nn.functional as F
from sklearn.metrics import precision_score, recall_score, f1_score, roc_auc_score, confusion_matrix
import numpy as np
import torch.nn as nn
import torch.optim as optim
from torch.utils.data import DataLoader
import json
import random
from models.detection.lstm.model import LSTM_Based_Detector
from models.detection.lstm.tokenization import build_vocab, ReasoningDataset, collate_fn, PAD_IDX, UNK_IDX

from models.common.utils import load_data, load_checkpoint, save_checkpoint, delete_checkpoint, setup_logging, save_model_outcome, check_data_integrity, load_glove_embeddings
from config import VOCAB_PATH, MODEL_SAVE_PATH

random.seed(42)


# Training Helpers

def train_model(model, train_loader, criterion_step, optimizer, device,log, cache_path, total_loss = [],start_epoch=0, epochs=10):
    model.to(device)
    total_loss = total_loss
    for epoch in range(start_epoch, epochs):
        model.train()
        loss = 0
        for cq, steps, step_labels in train_loader:
            cq, steps, step_labels = cq.to(device), steps.to(device), step_labels.to(device)
            optimizer.zero_grad()
            step_logits = model(cq, steps)
            loss_step = criterion_step(step_logits.view(-1, step_logits.shape[-1]), step_labels.view(-1))      # ensures shape [B]
            loss_step.backward()
            optimizer.step()
            loss += loss_step.item()
            # print("step_logits:", step_logits.shape)
            # print("step_labels:", step_labels.shape)
            # print("After view:", step_logits.view(-1, step_logits.shape[-1]).shape, step_labels.view(-1).shape)


        total_loss.append(loss)
        save_checkpoint(model,optimizer,epoch,total_loss, cache_path)
        log.info(f"Epoch [{epoch+1}/{epochs}] | Loss: {loss:.4f}")
    return total_loss

def train_test_split(array, test_size=0.2):
    random.shuffle(array)
    split_index = int(len(array) * (1 - test_size))
    return array[:split_index], array[split_index:]

def evaluate_model(model, test_loader, device, log):
    model.eval()

    # Initialize lists to store all true labels and predictions
    all_labels = []
    all_preds = []
    all_probs = [] # Needed for AUC-ROC

    with torch.no_grad():
        for batch in test_loader:
            if batch is None:
                continue

            cq, steps, step_labels = batch
            cq, steps, step_labels = cq.to(device), steps.to(device), step_labels.to(device)

            threshold = 0.4  # try values < 0.5


            step_logits = model(cq, steps)              # [B, N, C] where C is number of classes (e.g., 2 for binary)
            step_probs = F.softmax(step_logits, dim=-1) # [B, N, C]
            positive_probs = step_probs[..., 1]
            step_preds = (positive_probs > threshold).long()

            # Assuming 0 is padding and class 1 is 'Not Hallucinated', Class 2 is 'Hallucinated'
            # Adjust the masking based on your actual padding value (often 0 or -100)
            padding_value = -1
            mask = step_labels != padding_value

            # --- Flatten and Filter by Mask ---
            # 1. True Labels
            flat_labels = step_labels.masked_select(mask).cpu().numpy()

            # 2. Predictions
            flat_preds = step_preds.masked_select(mask).cpu().numpy()

            # 3. Probabilities for the POSITIVE class (assuming it's the last index, C-1)
            # You need the probability of the *positive* class for AUC-ROC
            positive_class_index = step_probs.shape[-1] - 1
            flat_probs = step_probs[..., positive_class_index].masked_select(mask).cpu().numpy()


            all_labels.extend(flat_labels)
            all_preds.extend(flat_preds)
            all_probs.extend(flat_probs)

    # Convert lists to NumPy arrays for metric calculation
    labels_np = np.array(all_labels)
    preds_np = np.array(all_preds)
    probs_np = np.array(all_probs)

    # Check for empty predictions
    if len(labels_np) == 0:
        log.info("Evaluation failed: No non-padded samples found.")
        return 0

    # --- 1. Accuracy (Overall Correctness) ---
    accuracy = np.mean(labels_np == preds_np)

    # --- 2. Precision, Recall, F1-Score (Focusing on the POSITIVE class) ---
    # We must define the positive class (the hallucinated label) for these metrics.
    # Assuming the "Hallucinated" label is the highest value in your labels (e.g., 1 or 2)
    # Adjust this if your 'hallucinated' class is label 1 or 2.
    # Let's assume the highest label is the target positive class (hallucination)
    positive_label = np.max(labels_np)

    try:
        # Precision: Out of all predicted hallucinations, how many were correct?
        precision = precision_score(labels_np, preds_np, pos_label=positive_label, average='binary', zero_division=0)
        # Recall: Out of all actual hallucinations, how many did we catch? (Also known as Sensitivity)
        recall = recall_score(labels_np, preds_np, pos_label=positive_label, average='binary', zero_division=0)
        # F1-Score: Harmonic mean of Precision and Recall. Good for imbalanced data.
        f1 = f1_score(labels_np, preds_np, pos_label=positive_label, average='binary', zero_division=0)
    except ValueError:
        # Use macro/weighted average if the problem is multi-class (>2 classes)
        precision = precision_score(labels_np, preds_np, average='macro', zero_division=0)
        recall = recall_score(labels_np, preds_np, average='macro', zero_division=0)
        f1 = f1_score(labels_np, preds_np, average='macro', zero_division=0)


    # --- 3. AUC-ROC (Area Under the Receiver Operating Characteristic Curve) ---
    # Measures the model's ability to distinguish between classes across all possible thresholds.
    # Essential for confidence-based detection.
    try:
        # Requires probabilities, not hard predictions
        auc_roc = roc_auc_score(labels_np, probs_np)
    except Exception as e:
        auc_roc = 0.0
        log.warning(f"AUC-ROC calculation failed (likely due to single class in batch): {e}")


    # --- 4. Confusion Matrix (Raw Counts) ---
    # Shows the count of True Positives, False Positives, etc.
    cm = confusion_matrix(labels_np, preds_np)


    # --- Logging Results ---
    log.info("-" * 40)
    log.info(f"Test Step-Level Accuracy: {accuracy:.4f}")
    log.info(f"Test Step-Level Precision: {precision:.4f}")
    log.info(f"Test Step-Level Recall: {recall:.4f}")
    log.info(f"Test Step-Level F1-Score: {f1:.4f}")
    log.info(f"Test Step-Level AUC-ROC: {auc_roc:.4f}")
    log.info(f"Confusion Matrix:\n{cm}")
    log.info("-" * 40)

    # Return the metrics of interest
    return accuracy, precision, recall, f1, auc_roc


#-------------------------------------------
#           MAIN FUNCTION
#-------------------------------------------

def main_training_loop(data,vocab_path, save_path,cache_path,log, embedding_dim = 100, hidden_dim = 64,embedding_path = None, pre_trained_emb = False,freeze_emb = False, epoch = 10 ):
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")

    train_data, test_data = train_test_split(data)
    vocab = build_vocab(train_data)
    vocab_cp = vocab.copy()
    print(f"Vocab size: {len(vocab)}")
    vocab_cp["<PAD>"] = PAD_IDX
    vocab_cp["<UNK>"] = UNK_IDX
    with open(vocab_path, "w") as f:
        json.dump(vocab_cp, f)

    pre_emb = None
    if pre_trained_emb:
        try:
            pre_emb = load_glove_embeddings(embedding_path, vocab, embedding_dim=embedding_dim)
            log.info(f"loaded {len(pre_emb)} vectors from {embedding_path}")
        except Exception as e:
            log.error(f"Failled to load embeddings. {e}")


    train_dataset = ReasoningDataset(train_data, vocab)
    train_loader = DataLoader(train_dataset, batch_size=16, shuffle=True, collate_fn=collate_fn)

    test_dataset = ReasoningDataset(test_data, vocab)
    test_loader = DataLoader(test_dataset, batch_size=16, shuffle=False, collate_fn=collate_fn)

    model = LSTM_Based_Detector(
        embedding_dim=embedding_dim,
        hidden_dim=hidden_dim,
        vocab_size=len(vocab) + 2,
        freeze_embeddings=freeze_emb,  # You can freeze if you want static GloVe,
        pretrained_embeddings=pre_emb
    )


# Calculate class weights from the training dataset labels
    # Flatten all step_labels into a 1D list to count occurrences
    all_train_labels = []
    for _, _, step_labels in train_dataset:
        all_train_labels.extend(step_labels)
    all_train_labels = np.array(all_train_labels)

    class_counts = np.bincount(all_train_labels)
    class_weights = 1.0 / class_counts
    class_weights = class_weights / class_weights.sum() * len(class_counts)  # normalize (optional)
    weights_tensor = torch.tensor(class_weights, dtype=torch.float).to(device)

    criterion_step = nn.CrossEntropyLoss(weights_tensor)
    optimizer = optim.Adam(model.parameters(), lr=0.001)

    start_epoch, _total_loss = load_checkpoint(model,optimizer,cache_path, device, log)
    total_loss = train_model(model, train_loader, criterion_step, optimizer, device,log,cache_path,total_loss=_total_loss,start_epoch = start_epoch, epochs=epoch)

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

    torch.save(model.state_dict(), save_path)
    save_model_outcome(cache_path.parent/"outcome.json",outcome, log)
    log.info(f"Training complete. Model saved to {save_path}")
    delete_checkpoint(cache_path, log)



if __name__ == "__main__":
    ROOT = pathlib.Path(__file__).resolve().parent

    LOG = setup_logging(log_file=ROOT / "training_output.log")
    LOG.info("Initiating training ... ")

    # injection_save_path = MODEL_SAVE_PATH / "injected_data/heuristics.json"
    # data_path = "data/injected_data/output/merge_output.json"
    data_path = "data/test_data/test_data.json"


    model_save_path = MODEL_SAVE_PATH / "lstm/model.pt"
    model_save_path.parent.mkdir(parents=True, exist_ok=True)

    cache_path = ROOT / "__model__/model.pt"
    cache_path.parent.mkdir(parents=True, exist_ok=True)

    vocab_path = VOCAB_PATH / "lstm.json"
    data = load_data(data_path)
    data = check_data_integrity(data)

    main_training_loop(data,vocab_path,model_save_path,cache_path, LOG, embedding_dim=100, hidden_dim=128)
