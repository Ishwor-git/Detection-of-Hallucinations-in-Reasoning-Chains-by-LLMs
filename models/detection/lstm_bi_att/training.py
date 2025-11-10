import pathlib
import torch
import numpy as np
import torch.nn as nn
import torch.optim as optim
from torch.utils.data import DataLoader
import json
import random
from models.detection.lstm_bi_att.model import LSTM_biAttention_HallucinationDetector
from models.detection.lstm.tokenization import build_vocab, ReasoningDataset, collate_fn, PAD_IDX, UNK_IDX
from models.detection.lstm.training import train_model, evaluate_model
from models.common.utils import load_data, load_checkpoint, delete_checkpoint, setup_logging, save_model_outcome, check_data_integrity, load_glove_embeddings, train_test_split
from config import VOCAB_PATH, MODEL_SAVE_PATH, GLOVE_PATH

random.seed(42)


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

    model = LSTM_biAttention_HallucinationDetector(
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
    data_path = "data/injected_data/output/filtered.json"
    # data_path = "data/test_data/test_data.json"


    model_save_path = MODEL_SAVE_PATH / "lstm_bi_att/model.pt"
    model_save_path.parent.mkdir(parents=True, exist_ok=True)

    cache_path = ROOT / "__model__/model.pt"
    cache_path.parent.mkdir(parents=True, exist_ok=True)

    vocab_path = VOCAB_PATH / "lstm_bi_att.json"
    data = load_data(data_path)
    data = check_data_integrity(data)

    main_training_loop(data,vocab_path,model_save_path,cache_path, LOG, embedding_path=GLOVE_PATH, pre_trained_emb=True,embedding_dim=100, hidden_dim=128, epoch=40)
