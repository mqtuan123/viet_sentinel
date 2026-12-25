import re
import unicodedata

def normalize_unicode(text: str) -> str:
    """Normalize Vietnamese Unicode text to NFC format."""
    if not isinstance(text, str):
        return ""

    text = unicodedata.normalize("NFC", text)
    text = re.sub(r"[\u200b\ufeff]", "", text)  # ký tự ẩn
    text = re.sub(r"[^\S\n]+", " ", text)       # gộp khoảng trắng, giữ \n
    text = re.sub(r" ?\n ?", "\n", text)        # bỏ khoảng trắng quanh \n
    text = re.sub(r"\n{3,}", "\n\n", text)      # tối đa 1 dòng trống
    return text.strip()


def compress_repeated_chars(text: str) -> str:
    """
    Reduce 3 or more consecutive repeated
    characters to 2 characters.
    """
    return re.sub(r"(.)\1{2,}", r"\1\1", text)
