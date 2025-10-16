import torch
from transformers import (
    T5ForConditionalGeneration,
    T5TokenizerFast
)

def load_model_and_tokenizer(model_name: str, special_tokens: list = None):
    tokenizer = T5TokenizerFast.from_pretrained(model_name)
    if special_tokens:
        tokenizer.add_tokens(special_tokens)
    model = T5ForConditionalGeneration.from_pretrained(model_name)
    model.resize_token_embeddings(len(tokenizer))
    return model, tokenizer


def generate_hallucination(model_dir: str, example: dict, make_input_text_fn, control_mode="type",
                           num_return_sequences=1, max_new_tokens=100):
    tokenizer = T5TokenizerFast.from_pretrained(model_dir)
    model = T5ForConditionalGeneration.from_pretrained(model_dir).to("cuda" if torch.cuda.is_available() else "cpu")

    inp = make_input_text_fn(example, control_mode)
    encoded = tokenizer(inp, return_tensors="pt").to(model.device)

    outputs = model.generate(
        input_ids=encoded["input_ids"],
        attention_mask=encoded["attention_mask"],
        max_new_tokens=max_new_tokens,
        num_return_sequences=num_return_sequences,
        do_sample=True,
        top_k=50,
        top_p=0.95,
        temperature=0.9,
    )

    preds = tokenizer.batch_decode(outputs, skip_special_tokens=True)
    return preds
