import re

_EMAIL = re.compile(r"[\w.+-]+@[\w-]+\.[\w.]+")
_PHONE = re.compile(r"(?:\+?62|0)8[\d\s-]{7,13}\d")
_LONG_NUMBER = re.compile(r"\d[\d\s.-]{5,}\d")


def mask(text):
    if not isinstance(text, str):
        return text
    text = _EMAIL.sub("[EMAIL]", text)
    text = _PHONE.sub("[NO_HP]", text)
    text = _LONG_NUMBER.sub("[ANGKA]", text)
    return text


def contains_pii(text) -> bool:
    if not isinstance(text, str):
        return False
    return bool(_EMAIL.search(text) or _PHONE.search(text) or re.search(r"\d{12,}", text))
