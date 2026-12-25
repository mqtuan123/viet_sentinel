from pyvi import ViTokenizer

from src.preprocessing.normalizer import (
    normalize_unicode,
    compress_repeated_chars,
)
from src.preprocessing.teencode import normalize_teencode
from src.preprocessing.emoji import normalize_emoji


def preprocess_text(text: str) -> str:
    if not isinstance(text, str):
        return ""

    text = normalize_unicode(text)
    text = normalize_emoji(text)
    text = normalize_teencode(text)
    text = compress_repeated_chars(text)
    return ViTokenizer.tokenize(text)


if __name__ == "__main__":
    sample = "Sp này đẹpppp 😍 nhưng ko tốt"

    print("Original:", sample)
    print("Processed:", preprocess_text(sample))
