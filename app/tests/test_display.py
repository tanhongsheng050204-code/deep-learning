import pandas as pd

from display import highlighted_words, to_csv


def test_comment_html_is_escaped():
    page = highlighted_words([("<script>", 0.4), ("ok", -0.2)], "negative")
    assert "<script>" not in page and "&lt;script&gt;" in page
    assert 'class="against"' in page


def test_no_highlight_when_no_word_matters():
    assert highlighted_words([("a", 0.001), ("b", -0.002)], "neutral") is None


def test_download_does_not_contain_live_formulas():
    text = to_csv(pd.DataFrame({"comment": ["=1+1", "@user hi", "banjir"]})).decode("utf-8-sig")
    assert text.splitlines()[1:] == ["'=1+1", "'@user hi", "banjir"]
