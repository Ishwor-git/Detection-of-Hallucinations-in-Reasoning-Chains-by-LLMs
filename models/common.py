import random
import json
import os
import torch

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

def save_checkpoint(model, optimizer, epoch, loss, filename="__model__/checkpoint.pth"):
    """Saves the training state after an epoch."""
    # Create a dictionary to hold the state
    checkpoint = {
        'epoch': epoch,
        'model_state_dict': model.state_dict(),
        'optimizer_state_dict': optimizer.state_dict(),
        'loss': loss,
        # You can add more info like hyperparameters, etc.
    }
    # Save the dictionary to disk
    torch.save(checkpoint, filename)

def load_checkpoint(model, optimizer, filename):
    """Loads a saved checkpoint and returns the loaded epoch and loss."""
    if not os.path.isfile(filename):
        print("No checkpoint found. Starting from scratch.")
        return 0, 0

    checkpoint = torch.load(filename)

    # Load the states
    model.load_state_dict(checkpoint['model_state_dict'])
    optimizer.load_state_dict(checkpoint['optimizer_state_dict'])

    start_epoch = checkpoint['epoch'] + 1  # Start from the next epoch
    loss = checkpoint['loss']

    print(f"Checkpoint loaded successfully from {filename}")
    print(f"Resuming training from epoch {start_epoch} with previous loss {loss}")

    return start_epoch, loss
