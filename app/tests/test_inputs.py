import pytest

from inputs import InputError, check_comment, guess_comment_column, read_csv


@pytest.mark.parametrize("text, expected", [
    ("Terima  kasih bomba!", "Terima kasih bomba!"),
    ("@polis_my tolong https://t.co/abc", "@user tolong http"),
    ("Bagus \U0001F621\U0001F621", "Bagus ??"),
])
def test_valid_comments_are_cleaned(text, expected):
    assert check_comment(text) == expected


@pytest.mark.parametrize("text, message", [
    ("", "no comment"), ("   \n", "no comment"), (None, "no comment"),
    ("\U0001F600\U0001F600", "No words"), ("12345 !!!", "No words"),
    ("@someone https://t.co/abc", "No words"),
    ("\u4f60\u597d\uff0c\u6d2a\u6c34\u5f88\u4e25\u91cd", "writing system"), ("a" * 2001, "2,001 characters"),
])
def test_unusable_comments_are_explained(text, message):
    with pytest.raises(InputError, match=message):
        check_comment(text)


def test_csv_keeps_blank_rows_and_words_like_na():
    table = read_csv("id,comment\n1,NA\n2,\n3,banjir\n".encode())
    assert table["comment"].tolist() == ["NA", "", "banjir"]


def test_csv_saved_by_older_excel():
    assert read_csv("comment\ncafé bagus\n".encode("cp1252"))["comment"][0] == "café bagus"


@pytest.mark.parametrize("data, message", [
    (b"", "empty"), (b"comment\n", "no rows"), (b'a,b\n1,2\n1,2,3,4\n', "CSV"),
    (b"\x89PNG\r\n\x1a\n\x00\x81\x8d", "CSV"),
    (b"comment\n" + b"ok\n" * 1001, "limit is 1,000"),
])
def test_bad_files_are_explained(data, message):
    with pytest.raises(InputError, match=message):
        read_csv(data)


def test_comment_column_is_guessed():
    assert guess_comment_column(["id", "Comment"]) == 1
    assert guess_comment_column(["id", "other"]) == 0


def test_oversized_tables_are_rejected():
    with pytest.raises(InputError, match="too many rows"):
        read_csv(b"comment\n" + b"banjir\n" * 1001)
    assert len(read_csv(b"comment\n" + b"banjir\n" * 1000)) == 1000


@pytest.mark.parametrize("data", [
    b"," * 3_000_000 + b"\nbanjir\n",             # wide header
    b"comment\rbanjir\r" + b"," * 1000 + b"\r",   # old Mac line endings
    b'"a\nb"' + b"," * 1000 + b"\nbanjir\n",      # line break inside quotes
    b"comment\nbanjir\n" + b"," * 1000 + b"\n",   # wide row further down
    b"\n" * 1100 + b"," * 1000 + b"\nbanjir\n",   # wide header after many blank lines
])
def test_too_many_columns_is_rejected(data):
    with pytest.raises(InputError, match="columns"):
        read_csv(data)


def test_line_breaks_and_commas_inside_a_comment_are_kept():
    comment = "banjir, teruk\nsangat" + "," * 60
    assert read_csv(f'id,comment\n1,"{comment}"\n'.encode())["comment"][0] == comment
