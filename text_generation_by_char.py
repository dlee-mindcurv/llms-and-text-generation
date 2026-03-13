from __future__ import annotations

import torch
import torch.nn as nn
import torch.optim as optim
from torch.utils.data import DataLoader
from transformers import AutoTokenizer

from helper import (
    start_time,
    time_since,
    ShakespeareDataset,
    TokenMapping,
    build_model,
    next_token,
    # Character-based helpers
    encode_text,
    # Subword-based helpers
    encode_text_from_tokenizer,
    tokenize_text_from_tokenizer,
)

import unicodedata


# Deterministic training
torch.manual_seed(0)

# Attempt GPU; if not, stay on CPU
device = torch.device('mps' if torch.backends.mps.is_available() else 'cpu')
print(device)


# Load data
DATA_FILE: str = './data/shakespeare_small.txt'

with open(DATA_FILE, 'r') as data_file:
    raw_text = data_file.read()

# print(f'Number of characters in text file: {len(raw_text):,}')


def normalize_text(text: str) -> str:
    # Lowercase the text
    normalized_text = text.lower()

    # Remove accents by decomposing unicode characters and filtering out combining marks
    normalized_text = ''.join(
        char for char in unicodedata.normalize('NFD', normalized_text)
        if unicodedata.category(char) != 'Mn'
    )

    return normalized_text

# normalized_text = normalize_text(raw_text[:500])
# print(normalized_text)

#Pretokenization - convert strings to a list

def pretokenize_text(text: str) -> list[str]:
    """Split text on blank spaces and punctuation."""
    import re
    tokens = re.split(r"[ ?,!:'\"\n]", text)
    return [token for token in tokens if token != '']

# TEST: Is your (normalized) text pretokenized the way you expected?
# Only the first 500 characters of the original text
# pretokenized_text = pretokenize_text(normalized_text)
# print(pretokenized_text)

# Tokenize
# Combine normalization and pretokenization steps
def tokenize_text(text: str) -> str | list[str]:
    normalized_text: str = normalize_text(text)
    pretokenized_text: str | list[str] = pretokenize_text(normalized_text)
    # Characters are already tokens so pretokenized text is already tokenized
    tokenized_text = pretokenized_text
    return tokenized_text

# TEST: Is your tokenized text the way you expected?
tokenized_text = tokenize_text(raw_text[:500])
# print(tokenized_text)

# Return a tuple, of the encoded text and the TokenMapping object
# The encoded text is a list of integers (IDs)
# The TokenMapping object is used to translate IDs back to tokens
encoded_text, character_mapping = encode_text(raw_text, tokenize_text)

n_tokens = character_mapping.n_tokens
print(f'Number of tokens: {n_tokens:,}')

dataset_size = len(encoded_text)
print(f'Size of dataset: {dataset_size:,} characters')


# Defining sequence length that will be taken in at a time by our model
sequence_length = 32 # Number of characters
batch_size = 32

train_dataset = ShakespeareDataset(encoded_text, sequence_length)
print(f'training dataset: {train_dataset}')

train_loader = DataLoader(
    train_dataset,
    shuffle=False, # Ensure deterministic training
    batch_size=batch_size,
)

# Defining the model to be trained and generate text with
model = build_model(n_tokens)
model.to(device)
criterion = nn.CrossEntropyLoss()
optimizer = optim.Adam(model.parameters())


def generate_text_by_char(
        input_str: str,
        model,
        token_mapping: TokenMapping = character_mapping,
        num_chars: int = 100,
        temperature: float = 1.0,
        topk: int | None = None,
) -> str:
    # Uses your character-based tokenizer
    tokenized_text: list[str] = tokenize_text(input_str)
    # Generates token-by-token and creates a list of those tokens
    generated_tokens = []
    for _ in range(num_chars):
        # Uses the input text and generated text (so far) to get next token
        new_char = next_token(
            tokenized_text=(tokenized_text + generated_tokens),
            model=model,
            token_mapping=token_mapping,
            # Temperature & top-k sampling used in determining the next token
            temperature=temperature,
            topk=topk,
            device=device,
        )
        generated_tokens.append(new_char)
    # Returns input string plus the full generated string (of generated tokens)
    full_text = ''.join(tokenized_text + generated_tokens)
    return full_text

TEST_PHRASE = 'To be or not to be'
# Use more epochs if not CPU device
epochs = 5 if device == 'mps' else 25

start = start_time()
for epoch in range(epochs):
    # Set model into "training mode"
    model.train()
    total_loss = 0
    for X_batch, y_batch in train_loader:
        optimizer.zero_grad()
        output = model(X_batch.to(device))
        loss = criterion(output.transpose(1, 2), y_batch.to(device))
        loss.backward()
        optimizer.step()
        total_loss += loss.item()

    print(f'Epoch {epoch + 1}/{epochs}, Loss: {total_loss / len(train_loader)}')
    print(f'[{time_since(start)} ({epoch} {epoch / epochs * 100}) {loss:.4f}]')
    print('-'*72)
    gen_output = generate_text_by_char(
        input_str=TEST_PHRASE,
        model=model,
        num_chars=100,
    )
    print(gen_output)


output = generate_text_by_char(
        input_str='To be or not to be',
        model=model,
        num_chars=100,
        temperature=1.0,
        topk=None,
)

print(output)