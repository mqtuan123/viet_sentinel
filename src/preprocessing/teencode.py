import re


TEENCODE_DICT = {
    "ko": "không",
    "k": "không",
    "hok": "không",
    "khum": "không",
    "mik": "mình",
    "mk": "mình",
    "dc": "được",
    "đc": "được",
    "j": "gì",
    "cx": "cũng",
    "nt": "nhắn tin",
    "vs": "với",
    "r": "rồi",
    "sp": "sản phẩm",
    "mn": "mọi người",
    "ib": "inbox",
}


def normalize_teencode(text: str) -> str:
    if not isinstance(text, str):
        return ""

    words = text.split()
    normalized_words = []

    for word in words:
        # Separate punctuation from the word
        match = re.fullmatch(
            r"([^\w]*)([\w]+)([^\w]*)",
            word,
            flags=re.UNICODE
        )

        if match:
            prefix, core, suffix = match.groups()
            replacement = TEENCODE_DICT.get(
                core.lower(),
                core
            )
            normalized_words.append(
                prefix + replacement + suffix
            )
        else:
            normalized_words.append(word)

    return " ".join(normalized_words)
