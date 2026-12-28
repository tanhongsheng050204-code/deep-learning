"""Turns results into safe HTML and a safe CSV. Comments come from the public, so never trust them."""
import html

COLORS = {"negative": "#b8472a", "neutral": "#756a60", "positive": "#2c7a5b"}
MIN_INFLUENCE = 0.01  # changes below one percentage point are treated as no effect


def highlighted_words(influence, label):
    """HTML with inline word-delta attribution tokens, or None if no single word made a real difference."""
    largest = max(abs(value) for _, value in influence)
    if largest < MIN_INFLUENCE:
        return None
    red, green, blue = (int(COLORS[label][i:i + 2], 16) for i in (1, 3, 5))
    tokens = []
    for word, value in influence:
        strength = abs(value) / largest
        safe_word = html.escape(word)
        delta_pct = f"{value:+.0%}"
        title = f"{value:+.1%}"
        if strength < 0.15:  # too small to be worth highlighting
            tokens.append(
                f'<span class="tok tok-flat" title="{title}">'
                f'<span class="tok-w">{safe_word}</span>'
                f'<span class="tok-d">0%</span></span>'
            )
        elif value > 0:
            bg_alpha = 0.08 + 0.18 * strength
            bd_alpha = 0.30 + 0.55 * strength
            tokens.append(
                f'<span class="tok tok-for" title="{title}" '
                f'style="background: rgba({red},{green},{blue},{bg_alpha:.2f}); '
                f'border-color: rgba({red},{green},{blue},{bd_alpha:.2f});">'
                f'<span class="tok-w">{safe_word}</span>'
                f'<span class="tok-d" style="color: rgb({red},{green},{blue});">{delta_pct}</span></span>'
            )
        else:
            tokens.append(
                f'<span class="against" title="{title}">'
                f'<span class="tok-w">{safe_word}</span>'
                f'<span class="tok-d">{delta_pct}</span></span>'
            )
    return f'<div class="words">{" ".join(tokens)}</div>'


def to_csv(results):
    """CSV bytes for download. Text that Excel would run as a formula gets a leading apostrophe."""
    safe = results.copy()
    safe["comment"] = [f"'{text}" if str(text).lstrip().startswith(("=", "+", "-", "@")) else text
                       for text in safe["comment"]]
    return safe.to_csv(index=False).encode("utf-8-sig")
