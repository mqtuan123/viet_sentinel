import unicodedata

from src.preprocessing.normalizer import (
    normalize_unicode,
    compress_repeated_chars
)

from src.preprocessing.teencode import normalize_teencode
from src.preprocessing.emoji import normalize_emoji

from src.preprocessing.pipeline import preprocess_text


def test_unicode_normalization():
    text = "Tôi yêu Việt Nam"

    result = normalize_unicode(text)

    assert result == "Tôi yêu Việt Nam"
    assert unicodedata.is_normalized("NFC", result)


def test_teencode():
    assert normalize_teencode("ko dc") == "không được"


def test_repeated_chars():
    assert compress_repeated_chars("đẹpppp") == "đẹpp"


def test_emoji():
    assert "EMO_POS" in normalize_emoji("Rất tốt 😍")


def test_empty_text():
    assert preprocess_text("") == ""


def test_none_text():
    assert preprocess_text(None) == ""


def test_full_pipeline():
    text = "sp nay đẹpppp 😍 ko tốt"

    result = preprocess_text(text)

    assert "sản_phẩm" in result
    assert "EMO_POS" in result
#     assert "không" in result
