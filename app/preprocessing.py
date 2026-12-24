"""Text cleaning shared by model training and the application."""
import re

EMOJI = re.compile("[\U0001F000-\U0001FAFF\u2600-\u27BF\u2B00-\u2BFF]"
                   "[\uFE0F\u200D\U0001F000-\U0001FAFF\u2600-\u27BF\u2B00-\u2BFF]*")


def clean_text(text):
    """Convert a comment into the form the model was trained on."""
    text = re.sub(r"https?://\S+|www\.\S+", "http", text)
    text = re.sub(r"@[\w.-]*\w", "@user", text)
    text = EMOJI.sub("??", text)
    return " ".join(text.split())
