from src.preprocess import clean_text


def test_clean_text_replaces_url_and_numbers():
    out = clean_text("Win $500 now! Visit http://x.com")
    assert "<url>" in out and "<num>" in out
    assert "http" not in out


def test_clean_text_lowercase():
    assert clean_text("HELLO") == "hello"
