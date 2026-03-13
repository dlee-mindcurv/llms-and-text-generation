"""
Hugging Face Text Tokenizer Example

Demonstrates core tokenization concepts using the Hugging Face transformers library
with the GPT-2 tokenizer (small download, no model weights needed).
"""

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



# Load a pretrained tokenizer
tokenizer = AutoTokenizer.from_pretrained("gpt2")

print("=== Model Max Token Lengths ===")
for model_name, tok in model_tokenizers.items():
    print(f"{model_name}: {tok.model_max_length}")
print()

sample_text = "Hugging Face tokenizers break text into subword tokens!"

# --- Basic encoding: text → token IDs ---
token_ids = tokenizer.encode(sample_text)
print("=== Basic Encoding ===")
print(f"Text:      {sample_text}")
print(f"Token IDs: {token_ids}")
print()

# --- Decoding: token IDs → text ---
decoded_text = tokenizer.decode(token_ids)
print("=== Decoding ===")
print(f"Decoded: {decoded_text}")
print()

# --- Token inspection: subword tokens ---
tokens = tokenizer.tokenize(sample_text)
print("=== Subword Tokens ===")
print(f"Tokens: {tokens}")
print(f"Count:  {len(tokens)}")
print()

# --- Vocabulary info ---
print("=== Vocabulary Info ===")
print(f"Vocab size:     {tokenizer.vocab_size}")
print(f"Special tokens: {tokenizer.all_special_tokens}")
print()

# --- Token ↔ ID mapping ---
print("=== Token ↔ ID Mapping ===")
ids_from_tokens = tokenizer.convert_tokens_to_ids(tokens)
tokens_from_ids = tokenizer.convert_ids_to_tokens(ids_from_tokens)
for tok, tid in zip(tokens_from_ids, ids_from_tokens):
    print(f"  {tok!r:20s} → {tid}")
print()

## MY
print("hello")
tokenizer.tokenize(sample_text)

# --- Batch encoding with padding/truncation ---
sentences = [
    "Short sentence.",
    "This is a considerably longer sentence to demonstrate padding behavior.",
    "Medium length example here.",
]

# GPT-2 tokenizer has no pad token by default; set it to eos_token for demo purposes
tokenizer.pad_token = tokenizer.eos_token

batch = tokenizer(
    sentences,
    padding=True,
    truncation=True,
    max_length=20,
    return_tensors=None,  # return plain Python lists
)

print("=== Batch Encoding (padding + truncation) ===")
for i, sentence in enumerate(sentences):
    print(f"  Input:     {sentence}")
    print (f" Text:      { tokenizer.convert_ids_to_tokens(batch['input_ids'][i]) } ")
    print(f"  Token IDs: {batch['input_ids'][i]}")
    print(f"  Attention: {batch['attention_mask'][i]}")
    print()
