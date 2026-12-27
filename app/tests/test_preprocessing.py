"""Unit tests for text cleaning shared between training and the Streamlit app."""
import pytest

from preprocessing import clean_text


@pytest.mark.parametrize("raw, expected", [
    ("Check https://example.com/news now", "Check http now"),
    ("Visit http://foo.my/path?a=1&b=2 please", "Visit http please"),
    ("Go to www.example.org/test today", "Go to http today"),
    ("Links: https://a.co and www.b.co", "Links: http and http"),
])
def test_urls_are_replaced_with_http(raw, expected):
    assert clean_text(raw) == expected


@pytest.mark.parametrize("raw, expected", [
    ("@polis_my tolong kami", "@user tolong kami"),
    ("Thanks @team.bomba-1 and @user2!", "Thanks @user and @user!"),
    ("No mention here", "No mention here"),
])
def test_mentions_are_replaced_with_user_token(raw, expected):
    assert clean_text(raw) == expected


@pytest.mark.parametrize("raw, expected", [
    ("Terbaik \U0001F44D", "Terbaik ??"),
    ("Marah betul \U0001F621\U0001F621", "Marah betul ??"),
    ("Hujan \u2614 lebat", "Hujan ?? lebat"),
])
def test_emojis_are_replaced_with_double_question_mark(raw, expected):
    assert clean_text(raw) == expected


def test_whitespace_is_collapsed_and_case_and_slang_preserved():
    raw = "  Wah   BAGUS\tsangat!!\n  takde  air lagi...  "
    assert clean_text(raw) == "Wah BAGUS sangat!! takde air lagi..."
