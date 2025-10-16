from transformers import T5Tokenizer, T5ForConditionalGeneration, Trainer, TrainingArguments
from datasets import Dataset

# Sample data  later to be imported from file
data = [
    {"input_text": "Step 1: All birds can fly. Step 2: Penguins are birds. Step 3: Penguins can fly.",
     "target_text": "Step 1: All birds can fly. Step 2: Penguins are birds. Step 3: Penguins cannot fly."},
]

# Convert to Hugging Face dataset format
dataset = Dataset.from_list(data)

# Initialize tokenizer and model
model_name = "t5-small"
tokenizer = T5Tokenizer.from_pretrained(model_name)
model = T5ForConditionalGeneration.from_pretrained(model_name)

# Tokenize function
def preprocess(data_batch):
    inputs = tokenizer(data_batch['input_text'], padding='max_length', truncation=True, max_length=512)
    targets = tokenizer(data_batch['target_text'], padding='max_length', truncation=True, max_length=512)
    inputs['labels'] = targets['input_ids']
    return inputs

# Prepare dataset
tokenized_dataset = dataset.map(preprocess, batched=True)

# Training arguments
training_args = TrainingArguments(
    output_dir='./results',
    evaluation_strategy='epoch',
    learning_rate=5e-5,
    per_device_train_batch_size=4,
    per_device_eval_batch_size=4,
    num_train_epochs=3,
    weight_decay=0.01
)

# Define Trainer
trainer = Trainer(
    model=model,
    args=training_args,
    train_dataset=tokenized_dataset,
    eval_dataset=tokenized_dataset
)

# Train model (fine-tuning)
trainer.train()

# Inference example
input_text = "Step 1: The earth is flat. Step 2: The sun orbits the earth."
inputs = tokenizer(input_text, return_tensors="pt")
outputs = model.generate(**inputs, max_length=50)
print("Injected hallucination:", tokenizer.decode(outputs[0], skip_special_tokens=True))
