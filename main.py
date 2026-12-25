from src.preprocessing.normalizer import normalize_unicode
from src.preprocessing.normalizer import compress_repeated_chars
from src.preprocessing.teencode import normalize_teencode
from src.preprocessing.emoji import normalize_emoji
text = "Tôi yêu Việt Nam"

print(normalize_unicode(text))

text = "sp nay dep nhung k tot"

print(normalize_teencode(text))
print(compress_repeated_chars("đẹpppppp"))
print(compress_repeated_chars("tệeeee"))
print(compress_repeated_chars("hayyyyy"))

text = "Sản phẩm rất tốt 😍😍"

print(normalize_emoji(text))