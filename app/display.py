"""Turns results into safe HTML and a safe CSV. Comments come from the public, so never trust them."""
import html

COLORS = {"negative": "#c8501a", "neutral": "#7a7a72", "positive": "#1f6fcb"}
MIN_INFLUENCE = 0.01  # changes below one percentage point are treated as no effect


def highlighted_words(influence, label):
    """HTML with influential words marked, or None if no single word made a real difference."""
    largest = max(abs(value) for _, value in influence)
    if largest < MIN_INFLUENCE:
        return None
    red, green, blue = (int(COLORS[label][i:i + 2], 16) for i in (1, 3, 5))
    spans = []
    for word, value in influence:
        strength = abs(value) / largest
        word = html.escape(word)
        if strength < 0.15:  # too small to be worth showing
            spans.append(f"<span>{word}</span>")
        elif value > 0:
            spans.append(f'<span title="{value:+.1%}" style="background: '
                         f'rgba({red},{green},{blue},{0.1 + 0.3 * strength:.2f})">{word}</span>')
        else:
            spans.append(f'<span class="against" title="{value:+.1%}">{word}</span>')
    return f'<div class="words">{" ".join(spans)}</div>'


def to_csv(results):
    """CSV bytes for download. Text that Excel would run as a formula gets a leading apostrophe."""
    safe = results.copy()
    safe["comment"] = [f"'{text}" if str(text).lstrip().startswith(("=", "+", "-", "@")) else text
                       for text in safe["comment"]]
    return safe.to_csv(index=False).encode("utf-8-sig")
