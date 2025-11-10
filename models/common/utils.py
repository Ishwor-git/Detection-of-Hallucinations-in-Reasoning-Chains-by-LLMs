import random
import json
import os
import torch
import logging

#-------------------------------------------
#           DATA
#-------------------------------------------

def train_test_split(array, test_size=0.2):
    random.shuffle(array)
    split_index = int(len(array) * (1 - test_size))
    return array[:split_index], array[split_index:]

def load_data(path):
    with open(path, "r", encoding="utf-8") as f:
        return json.load(f)

def check_data_integrity(data):
    count_missed_data = 0
    clean_data = list()
    for item in data:
        if len(item["reasoning_steps"]) != len(item["step_labels"]):
            count_missed_data += 1
            continue
        clean_data.append(item)
    print(f"{count_missed_data} faaulty data removed")
    return clean_data

# -----------------------------
# GloVe loader
# -----------------------------
def load_glove_embeddings(glove_path, vocab, embedding_dim=100):
    embeddings = torch.randn(len(vocab)+2, embedding_dim) * 0.01
    with open(glove_path, "r", encoding="utf-8") as f:
        for line in f:
            parts = line.strip().split()
            word = parts[0]
            vector = torch.tensor([float(x) for x in parts[1:]], dtype=torch.float)
            if word in vocab:
                embeddings[vocab[word]] = vector
    return embeddings


#-------------------------------------------
#           MODEL CACHING
#-------------------------------------------

def save_checkpoint(model, optimizer, epoch, total_loss, filename="__model__/checkpoint.pth"):
    """Saves the training state after an epoch."""
    # Create a dictionary to hold the state
    checkpoint = {
        'epoch': epoch,
        'model_state_dict': model.state_dict(),
        'optimizer_state_dict': optimizer.state_dict(),
        'loss': total_loss,
        # You can add more info like hyperparameters, etc.
    }
    # Save the dictionary to disk
    torch.save(checkpoint, filename)

def load_checkpoint(model, optimizer, filename, device, log):
    """Loads a saved checkpoint and returns the loaded epoch and loss."""
    if not os.path.isfile(filename):
        log.info("No checkpoint found. Starting from scratch.")
        return 0, []

    checkpoint = torch.load(filename, map_location=device)

    # Load the states
    model.load_state_dict(checkpoint['model_state_dict'])

    model.to(device)
    optimizer.load_state_dict(checkpoint['optimizer_state_dict'])

    start_epoch = checkpoint['epoch'] + 1  # Start from the next epoch
    loss = checkpoint['loss']

    log.info(f"Checkpoint loaded successfully from {filename}")
    log.info(f"Resuming training from epoch {start_epoch} with previous loss {loss[-1]}")

    return start_epoch, loss

def delete_checkpoint(cache_path, log):
    if os.path.exists(cache_path):
        try:
            os.remove(cache_path)
            log.info(f"Successfully deleted cache file: {cache_path}")
        except OSError as e:
            log.info(f"Error: {cache_path} : {e.strerror}")
    else:
        log.info(f"File does not exist: {cache_path}")

def save_model_outcome(save_path:str, outcome:dict, log, indent=4):
    try:
        with open(save_path, 'w', encoding='utf-8') as f:
            json.dump(outcome, f, indent=indent)
    except TypeError as e:
        log.error(f"Error: Dictionary contains unsupported data types for JSON serialization. Details: {e}")
    except Exception as e:
        log.print(f"An unexpected error occurred: {e}")


#-------------------------------------------
#           LOGGING
#-------------------------------------------

def setup_logging(log_file='training.log'):
    """Configures the logging system."""

    # 1. Basic configuration: output format, date format, and log file
    logging.basicConfig(
        level=logging.INFO, # Set the minimum level to capture
        format='%(asctime)s - %(levelname)s - %(message)s',
        datefmt='%Y-%m-%d %H:%M:%S',
        handlers=[
            # Console handler
            logging.StreamHandler(),
            # File handler
            logging.FileHandler(log_file)
        ]
    )
    # Get the root logger instance
    return logging.getLogger()
