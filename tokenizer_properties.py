"""
Hugging Face Text Tokenizer Example

Demonstrates core tokenization concepts using the Hugging Face transformers library
with the GPT-2 tokenizer (small download, no model weights needed).
"""

sample_text = "Hugging Face tokenizers break text into subword tokens!"


from transformers import AutoTokenizer

model_names = [
    "gpt2",
    "bert-base-cased",
    'xlm-roberta-base',
    'google/pegasus-xsum',
    'allenai/longformer-base-4096'
]

model_tokenizers = {
    model_name: AutoTokenizer.from_pretrained(model_name)
    for model_name in model_names
}

print("=== Model Max Token Lengths ===")
for model_name, tokenizer in model_tokenizers.items():
    print(f"{model_name}: {tokenizer.model_max_length}")
print()

print("=== Model Special Tokens ===")
for model_name, tokenizer in model_tokenizers.items():
    print(f"{model_name}: {tokenizer.all_special_tokens}")
    print ("\n")
print()

print(f"{model_tokenizers['bert-base-cased'].unk_token}")



tokenized_text = model_tokenizers['bert-base-cased'].tokenize(sample_text);

print(f"Tokens: {tokenized_text}")

