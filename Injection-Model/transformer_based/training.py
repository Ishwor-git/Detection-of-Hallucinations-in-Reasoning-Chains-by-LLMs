import json
import numpy as np
import torch
from transformers import (
    Seq2SeqTrainingArguments,
    Seq2SeqTrainer,
    DataCollatorForSeq2Seq
)
import evaluate

from preprocess import load_pairs, split_data, HalluPairDataset, make_input_text
from model import load_model_and_tokenizer

def main(config_path: str, data_path: str):
    # Load config
    with open(config_path, "r") as f:
        cfg = json.load(f)

    model_name = cfg["model_name"]
    max_input_length = cfg["max_input_length"]
    max_target_length = cfg["max_target_length"]
    batch_size = cfg["batch_size"]
    num_epochs = cfg["num_epochs"]
    lr = cfg["learning_rate"]
    output_dir = cfg["output_dir"]
    train_fraction = cfg["train_fraction"]
    control_mode = cfg["control_mode"]

    # Load and prepare data
    examples = load_pairs(data_path)
    print(f"Loaded {len(examples)} examples.")

    types = sorted({e.get("hallucination_type", "generic") for e in examples})
    special_tokens = ["<HALLU>"] + [f"<TYPE:{t}>" for t in types]

    model, tokenizer = load_model_and_tokenizer(model_name, special_tokens)
    train_exs, val_exs = split_data(examples, train_fraction)

    train_dataset = HalluPairDataset(train_exs, tokenizer, max_input_length, max_target_length, control_mode)
    val_dataset = HalluPairDataset(val_exs, tokenizer, max_input_length, max_target_length, control_mode)
    data_collator = DataCollatorForSeq2Seq(tokenizer, model=model)

    rouge = evaluate.load("rouge")

    def compute_metrics(eval_pred):
        preds, labels = eval_pred
        if isinstance(preds, tuple):
            preds = preds[0]
        decoded_preds = tokenizer.batch_decode(preds, skip_special_tokens=True)
        labels = np.where(labels != -100, labels, tokenizer.pad_token_id)
        decoded_labels = tokenizer.batch_decode(labels, skip_special_tokens=True)
        result = rouge.compute(predictions=decoded_preds, references=decoded_labels)
        return {"rouge1": result["rouge1"], "rougeL": result["rougeL"]}

    training_args = Seq2SeqTrainingArguments(
        output_dir=output_dir,
        per_device_train_batch_size=batch_size,
        per_device_eval_batch_size=batch_size,
        predict_with_generate=True,
        fp16=torch.cuda.is_available(),
        num_train_epochs=num_epochs,
        learning_rate=lr,
        save_total_limit=3,
        save_strategy="epoch",
        logging_dir=f"{output_dir}/logs",
        logging_steps=50,
        report_to="none",
    )

    trainer = Seq2SeqTrainer(
        model=model,
        args=training_args,
        train_dataset=train_dataset,
        eval_dataset=val_dataset,
        data_collator=data_collator,
        tokenizer=tokenizer,
        compute_metrics=compute_metrics,
    )

    trainer.train()
    trainer.save_model(output_dir)
    tokenizer.save_pretrained(output_dir)
    print(f"Training complete. Model and tokenizer saved to {output_dir}")


if __name__ == "__main__":

    config_path = "config.json"
    data_path = "../../data/knights_and_knave/injection/gemini.json"
    main(config_path, data_path)
