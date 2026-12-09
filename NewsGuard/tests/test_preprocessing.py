from newsguard.preprocessing import clean_text
def test_url_removed():
    assert "https" not in clean_text("Read https://example.com today")
