import re


# Unicode emoji mapping
EMOJI_DICT = {
    # Positive
    "😍": " EMO_POS ",
    "❤️": " EMO_POS ",
    "❤": " EMO_POS ",
    "😊": " EMO_POS ",
    "😂": " EMO_POS ",
    "👍": " EMO_POS ",
    "🤣": " EMO_POS ",
    "🥰": " EMO_POS ",
    "😆": " EMO_POS ",
    "😁": " EMO_POS ",
    "😄": " EMO_POS ",
    "💕": " EMO_POS ",
    "💖": " EMO_POS ",
    "👏": " EMO_POS ",

    # Negative
    "😡": " EMO_NEG ",
    "😭": " EMO_NEG ",
    "😞": " EMO_NEG ",
    "👎": " EMO_NEG ",
    "😢": " EMO_NEG ",
    "😠": " EMO_NEG ",
    "😤": " EMO_NEG ",
    "💔": " EMO_NEG ",
    "🤬": " EMO_NEG ",
    "😫": " EMO_NEG ",

    # Neutral
    "😐": " EMO_NEU ",
    "😶": " EMO_NEU ",
    "🤔": " EMO_NEU ",
    "🙄": " EMO_NEU ",
}


# Emoji shortcode mapping
SHORTCODE_DICT = {
    # Positive
    "heart_eyes": "EMO_POS",
    "heart": "EMO_POS",
    "smile": "EMO_POS",
    "smiley": "EMO_POS",
    "grin": "EMO_POS",
    "laughing": "EMO_POS",
    "joy": "EMO_POS",
    "rofl": "EMO_POS",
    "rolling_on_the_floor_laughing": "EMO_POS",
    "thumbsup": "EMO_POS",
    "+1": "EMO_POS",
    "blush": "EMO_POS",
    "heart_emoji": "EMO_POS",
    "clap": "EMO_POS",
    "sparkling_heart": "EMO_POS",
    "two_hearts": "EMO_POS",
    "smiling_face_with_heart_eyes": "EMO_POS",
    "smiling_face_with_hearteyes": "EMO_POS",
    "smiling_face_with_heart_eyes": "EMO_POS",

    # Negative
    "sob": "EMO_NEG",
    "cry": "EMO_NEG",
    "disappointed": "EMO_NEG",
    "angry": "EMO_NEG",
    "rage": "EMO_NEG",
    "thumbsdown": "EMO_NEG",
    "-1": "EMO_NEG",
    "broken_heart": "EMO_NEG",
    "triumph": "EMO_NEG",
    "scream": "EMO_NEG",

    # Neutral
    "neutral_face": "EMO_NEU",
    "expressionless": "EMO_NEU",
    "thinking_face": "EMO_NEU",
    "thinking": "EMO_NEU",
    "unamused": "EMO_NEU",
}


def normalize_emoji(text: str) -> str:
    """
    Normalize Unicode emojis and emoji shortcodes
    into sentiment tokens.
    """
    if not isinstance(text, str):
        return ""

    # Normalize Unicode emojis
    for emoji, replacement in EMOJI_DICT.items():
        text = text.replace(emoji, replacement)

    # Normalize emoji shortcodes
    pattern = re.compile(r":([a-zA-Z0-9_+-]+):")

    def replace_shortcode(match):
        shortcode = match.group(1).lower()

        replacement = SHORTCODE_DICT.get(shortcode)

        if replacement:
            return f" {replacement} "

        # Keep unknown shortcodes unchanged
        return match.group(0)

    text = pattern.sub(replace_shortcode, text)

    return text
