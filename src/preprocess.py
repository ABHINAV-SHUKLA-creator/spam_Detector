import re

URL_RE = re.compile(r"(https?://\S+|www\.\S+)")
NUM_RE = re.compile(r"\d+")
NON_ALNUM_RE = re.compile(r"[^a-z\s<>]")


def clean_text(text: str) -> str:
    """Lowercase, replace URLs/numbers with tokens, strip punctuation."""
    text = str(text).lower()
    text = URL_RE.sub(" <url> ", text)
    text = NUM_RE.sub(" <num> ", text)
    text = NON_ALNUM_RE.sub(" ", text)
    return re.sub(r"\s+", " ", text).strip()
