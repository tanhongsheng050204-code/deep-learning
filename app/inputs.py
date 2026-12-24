"""Checks on what the user typed or uploaded, before it reaches the model."""
import io
import unicodedata

import pandas as pd

from preprocessing import clean_text

MAX_CHARACTERS = 2000
MAX_ROWS = 1000
MAX_COLUMNS = 50
LIKELY_COLUMNS = ("comment/tweet", "comment", "comments", "text", "tweet", "komen", "content")


class InputError(ValueError):
    """The input cannot be used. The message is written for the user."""


def check_comment(value):
    """Return the comment ready for the model, or raise InputError."""
    text = "" if pd.isna(value) else str(value).strip()
    if not text:
        raise InputError("There is no comment here. Type or paste one first.")
    if len(text) > MAX_CHARACTERS:
        raise InputError(f"This is {len(text):,} characters long. The limit is "
                         f"{MAX_CHARACTERS:,}, so shorten it or split it up.")

    cleaned = clean_text(text)
    words = cleaned.replace("@user", " ").split()
    letters = [c for word in words if word != "http" for c in word if c.isalpha()]
    if not letters:
        raise InputError("No words found. Links, usernames, numbers and emojis alone "
                         "do not give the model enough to judge.")
    latin = sum("LATIN" in unicodedata.name(c, "") for c in letters)
    if latin / len(letters) < 0.5:
        raise InputError("This looks like another writing system. The model only "
                         "learned Malay and English.")
    return cleaned


def read_csv(data):
    """Read uploaded CSV bytes into a table of text, or raise InputError."""
    if not data.strip():
        raise InputError("This file is empty.")
    # Checked before parsing, so that an oversized table cannot use up the server's memory.
    if data.lstrip().split(b"\n", 1)[0].count(b",") >= MAX_COLUMNS:
        raise InputError(f"This file has more than {MAX_COLUMNS} columns. Keep only the column with "
                         "the comments.")
    for encoding in ("utf-8-sig", "cp1252"):
        try:
            table = pd.read_csv(io.BytesIO(data), dtype=str, encoding=encoding,
                                keep_default_na=False, nrows=MAX_ROWS + 1)
            break
        except UnicodeDecodeError:
            continue
        except (pd.errors.ParserError, pd.errors.EmptyDataError):
            raise InputError("This file could not be read as a CSV table. In Excel, use "
                             "Save As and choose CSV UTF-8.") from None
    else:
        raise InputError("This file is not plain text. In Excel, use Save As and choose "
                         "CSV UTF-8.")
    if table.empty:
        raise InputError("This file has column names but no rows.")
    if len(table) > MAX_ROWS:
        raise InputError(f"This file has too many rows. The limit is {MAX_ROWS:,}, "
                         "so split it into smaller files.")
    return table


def guess_comment_column(columns):
    """Position of the column most likely to hold the comments."""
    names = [str(column).strip().lower() for column in columns]
    return next((names.index(name) for name in LIKELY_COLUMNS if name in names), 0)
