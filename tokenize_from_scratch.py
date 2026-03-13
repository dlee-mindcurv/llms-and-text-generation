#  This is an exercise where we create our own tokenizer
import unicodedata


# Sample text
sample_text = '''Mr. Louis continued to say, "Penguins are important, 
but we mustn't forget the nuumber 1 priority: the READER!"
'''

print(sample_text)

# Normalization, convert to lower case, remove punctuation, etc.

def normalize_text(text: str) -> str:
    # TODO: Normalize incoming text; can be multiple actions

    # Convert to lowercase
    text = text.lower()

    text = ''.join(char for char in text if unicodedata.category(char) != 'Mn')

    # Remove all punctuation except exclamation marks, question marks, and apostrophes
    text = ''.join(char for char in text if char in "!?'" or not unicodedata.category(char).startswith('P'))
    normalized_text = text
    return normalized_text


normalized_text  = normalize_text(sample_text)

# Pretpkenization
# Take the normalized text and split it into smaller pieces

def pretokenize_text(text: str) -> list:
    # Split text on blank spaces and punctuation
    import re
    tokens = re.findall(r"[^\s!?',;.:\-—\"()]+|[!?',;.:\-—\"()]", text)
    return tokens


# Combine normalization and pretokenization steps before breaking things further
def tokenize_text(text: str) -> list[str]:
    # Apply normalization & pretokenization steps
    normalized_text: str = normalize_text(text)
    pretokenized_text: list[str] = pretokenize_text(normalized_text)
    tokens = pretokenized_text
    return tokens
pretokenized_text = pretokenize_text(normalized_text)

normalized_text = normalize_text(sample_text)
pretokenize_text(normalized_text)


tokenized_text = tokenize_text(sample_text)

print(f"tokenize_text text: {tokenized_text}")

#Post Processing - add special tokens

def postprocess_tokens(tokens: list[str]) -> list[str]:
    # TODO: Add beginning and end of sequence tokens to your tokenized text
    # Can use a format like '[BOS]' & '[EOS]'
    updated_tokens = ['[BOS]'] + tokens + ['[EOS]']
    return updated_tokens


# Test full pipeline (normalizing, pretokenizing, tokenizing, & postprocessing)
tokens = tokenize_text(sample_text)
tokens = postprocess_tokens(tokens)

print(tokens)