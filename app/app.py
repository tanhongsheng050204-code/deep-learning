"""Malay-English comment sentiment app. Run with: streamlit run app.py"""
import os
from pathlib import Path

import altair as alt
import pandas as pd
import streamlit as st

from display import COLORS, highlighted_words, to_csv
from inputs import MAX_CHARACTERS, MAX_ROWS, InputError, check_comment, guess_comment_column, read_csv
from onnx_predictor import LABELS, OnnxEnsembleModel, OnnxModelError, download_onnx_ensemble, resolve_model_tags

MODEL_DIR = Path(os.environ.get("MODEL_DIR", Path(__file__).resolve().parent.parent / "model"))
ENSEMBLE_DIR = Path(os.environ.get("ENSEMBLE_DIR", Path(__file__).resolve().parent.parent / "model_ensemble"))
DEFAULT_ENSEMBLE_REPO = "ttanhs/malay-english-sentiment-ensemble"
CACHE_VERSION = "r4-onnx-v3"  # bump to invalidate @st.cache_resource on Streamlit Cloud hot-reload
UNSURE_BELOW = 0.6  # below this, tell the user the model is not confident
EXAMPLES = {
    "Thanks": "Terima kasih abang bomba, cepat sampai tolong kami",
    "Complaint": "Banjir lagi, longkang tersumbat tapi tak ada orang peduli",
    "Question": "What time does the road open tomorrow?",
    "Sarcasm": "Wah bagus sangat, jalan baru siap dah berlubang",
}
STYLE = """
<style>
h1 { text-transform: uppercase; line-height: 1 !important; }
.stButton button, .stFormSubmitButton button, .stDownloadButton button { border-radius: 999px; }
button[kind^="primary"] { background: #ffc53d; border-color: #ffc53d; color: #171a17; font-weight: 600; }
button[kind^="primary"]:hover { background: #ffb20f; border-color: #ffb20f; color: #171a17; }
.verdict { font-family: Anton, Impact, sans-serif; font-size: 2.75rem; line-height: 1.1;
           text-transform: uppercase; }
.words { line-height: 2.3; font-size: 1.05rem; overflow-wrap: anywhere; }
.words span { padding: .2rem .35rem; border-radius: 6px; }
.words .against { border-bottom: 2px dashed #171a17; border-radius: 6px 6px 0 0; }
</style>
"""


@st.cache_resource(show_spinner="Loading 5-State ONNX INT8 model. This happens once.")
def load_onnx_ensemble(folder, modified, model_tags, version=CACHE_VERSION):
    return OnnxEnsembleModel(folder, model_tags=model_tags)


@st.cache_resource(show_spinner="Downloading 5-State ONNX INT8 model (569 MB). This takes ~20–40 seconds.")
def fetch_onnx_ensemble(repo, folder, model_tags, version=CACHE_VERSION):
    download_onnx_ensemble(repo, folder, setting("HF_TOKEN"), model_tags=model_tags)


@st.cache_resource(show_spinner="Loading the model. This happens once.")
def load_model(folder, modified, version=CACHE_VERSION):  # `modified` & `version` reload when files/code change
    from predictor import SentimentModel
    return SentimentModel(folder)


def setting(name):
    """Reads a value from the hosting site's secrets, or from an environment variable."""
    try:
        return st.secrets.get(name) or os.environ.get(name)
    except FileNotFoundError:  # no secrets file, which is normal on your own computer
        return os.environ.get(name)


@st.cache_resource(show_spinner="Downloading the model (1.1 GB). This can take a few minutes.")
def fetch_model(repo, folder, version=CACHE_VERSION):
    from download import download_model
    download_model(repo, folder, setting("HF_TOKEN"))


def get_model():
    # On hosted Streamlit Cloud (MODEL_REPO set & no explicit local MODEL_DIR override),
    # default to our zero-Torch 1.13B ONNX INT8 5-state ensemble unless DISABLE_ONNX_ENSEMBLE is set.
    explicit_local = bool(os.environ.get("MODEL_DIR"))
    repo = setting("MODEL_REPO")
    ensemble_repo = setting("ENSEMBLE_REPO") or (
        DEFAULT_ENSEMBLE_REPO if (repo and not explicit_local and not setting("DISABLE_ONNX_ENSEMBLE")) else None
    )
    if ensemble_repo:
        try:
            model_tags = resolve_model_tags(setting("ONNX_MODELS"))
            fetch_onnx_ensemble(ensemble_repo, str(ENSEMBLE_DIR), model_tags, CACHE_VERSION)
            mfile = ENSEMBLE_DIR / "ensemble_results.json"
            return load_onnx_ensemble(
                str(ENSEMBLE_DIR),
                mfile.stat().st_mtime if mfile.exists() else 0,
                model_tags,
                CACHE_VERSION,
            )
        except OnnxModelError as error:
            st.warning(f"Falling back to single XLM-T model ({error})")

    from predictor import ModelError
    weights = MODEL_DIR / "model.safetensors"
    sarc_head = MODEL_DIR / "sarcasm_head.safetensors"
    res_file = MODEL_DIR / "results.json"
    try:
        if repo:
            fetch_model(repo, str(MODEL_DIR), CACHE_VERSION)
        stamp = (
            weights.stat().st_mtime if weights.exists() else 0,
            sarc_head.stat().st_mtime if sarc_head.exists() else 0,
            res_file.stat().st_mtime if res_file.exists() else 0,
        )
        return load_model(str(MODEL_DIR), stamp, CACHE_VERSION)
    except ModelError as error:
        st.error(f"**The app has no usable model yet.** {error}")
        if not repo:
            st.markdown(f"""
1. Download the trained model from the link in `README.md`.
2. Put the model files directly inside `{MODEL_DIR}`.
3. Refresh this page.
""")
        st.stop()


def probability_chart(probabilities):
    data = pd.DataFrame({"Sentiment": [label.title() for label in LABELS],
                         "Probability": probabilities})
    base = alt.Chart(data).encode(
        y=alt.Y("Sentiment", sort=None, title=None, axis=alt.Axis(ticks=False, domain=False)),
        x=alt.X("Probability", scale=alt.Scale(domain=[0, 1.12]), axis=None),
        tooltip=["Sentiment", alt.Tooltip("Probability", format=".1%")])
    bars = base.mark_bar(size=22, cornerRadiusEnd=4).encode(color=alt.Color(
        "Sentiment", legend=None,
        scale=alt.Scale(domain=list(data["Sentiment"]), range=list(COLORS.values()))))
    labels = base.mark_text(align="left", dx=6, fontSize=14, color="#171a17").encode(
        text=alt.Text("Probability", format=".0%"))
    st.altair_chart((bars + labels).properties(height=130), width="stretch")


def show_result(result):
    probabilities = result["probabilities"]
    best = max(range(len(LABELS)), key=lambda i: probabilities[i])
    label, confidence = LABELS[best], probabilities[best]

    left, right = st.columns([1, 1.4], gap="large")
    with left:
        st.caption("The model reads this as")
        st.html(f'<div class="verdict" style="color: {COLORS[label]}">{label}</div>')
        st.write(f"{confidence:.0%} model confidence")
    with right:
        probability_chart(probabilities)

    sarc_prob = result.get("sarcasm_probability")
    sarc_threshold = result.get("sarcasm_threshold", 0.5)
    if sarc_prob is not None and sarc_prob >= sarc_threshold:
        st.warning(f"**Sarcasm likely ({sarc_prob:.0%}).** Positive-sounding words in sarcastic comments "
                   "are often meant as complaints. Read the comment carefully before relying on the label.")
    if confidence < UNSURE_BELOW:
        st.warning("The model is unsure about this one. Read the comment yourself before relying on it.")
    if result["cut_off"]:
        st.info("This comment is longer than the model can read, so the end was ignored.")

    st.subheader("Which words mattered")
    influence = result["influence"]
    if not influence:
        st.write("This needs at least two words.")
        return
    marked = highlighted_words(influence, label)
    if marked:
        st.html(marked)
        st.caption(f"Shaded words pushed the model towards {label}; darker means stronger. Words with a "
                   "dashed line pushed against it. Each word was removed in turn to see how the result "
                   "changed, so this shows what the model reacted to, not why a person feels that way.")
    else:
        st.write("No single word made a real difference to this result.")
    with st.expander("See the numbers"):
        st.dataframe(pd.DataFrame(influence, columns=["Word", "Influence"]), hide_index=True,
                     column_config={"Influence": st.column_config.NumberColumn(
                         format="percent", help=f"Change in the {label} probability due to this word")})


def single_comment(model):
    st.write("Paste one public comment in Malay, English or a mix of both.")
    with st.container(horizontal=True):
        for name, text in EXAMPLES.items():
            st.button(f"Try: {name}", key=f"example_{name}",
                      on_click=lambda text=text: st.session_state.update(comment=text, result=None))

    with st.form("single", border=False):
        comment = st.text_area("Comment", key="comment", height=120,
                               placeholder="Contoh: jalan ni dah lama rosak, bila nak baiki?",
                               help=f"Up to {MAX_CHARACTERS:,} characters")
        context = ""
        if getattr(model, "supports_context", False):
            context = st.text_input(
                "Post / topic context (optional)",
                key="context",
                placeholder="Optional: e.g. Banjir di Kampung Iboi, Baling Kedah — helps on short replies & sarcasm",
                help="Leave blank to classify the comment on its own.",
            )
        submitted = st.form_submit_button("Check sentiment", type="primary")

    if submitted:
        st.session_state.result = None
        try:
            text = check_comment(comment)
        except InputError as error:
            st.error(str(error))
            return
        model_input = model.format_with_context(text, context=context) if hasattr(model, "format_with_context") else text
        with st.spinner("Reading the comment"):
            probabilities_batch, sarc_batch = model.predict_with_sarcasm([model_input])
            probabilities = probabilities_batch[0]
            st.session_state.result = {
                "probabilities": probabilities,
                "sarcasm_probability": sarc_batch[0] if sarc_batch is not None else None,
                "sarcasm_threshold": getattr(model, "sarcasm_threshold", 0.5),
                "cut_off": model.is_cut_off(model_input),
                "used_context": bool(getattr(model, "supports_context", False) and context.strip()),
                "influence": model.explain(text, probabilities, context=context) if getattr(model, "supports_context", False) else model.explain(text, probabilities)}
    if st.session_state.get("result"):
        with st.container(border=True):
            show_result(st.session_state.result)


def classify_table(model, comments, contexts=None):
    """One row per comment. Unusable comments are kept, with the reason."""
    rows, usable = [], []
    ctx_iter = contexts if contexts is not None else [None] * len(comments)
    for comment, ctx in zip(comments, ctx_iter):
        row = {"comment": comment, "sentiment": "skipped", "confidence": None,
               **{label: None for label in LABELS}, "note": ""}
        try:
            cleaned = check_comment(comment)
            formatted = model.format_with_context(cleaned, context=ctx) if hasattr(model, "format_with_context") else cleaned
            usable.append((row, formatted))
        except InputError as error:
            row["note"] = str(error)
        rows.append(row)
    if usable:
        bar = st.progress(0.0, "Reading the comments")
        predictions, sarc_predictions = model.predict_with_sarcasm(
            [text for _, text in usable],
            on_progress=lambda done: bar.progress(done, "Reading the comments"),
        )
        bar.empty()
        for idx, ((row, _), probabilities) in enumerate(zip(usable, predictions)):
            row.update(zip(LABELS, probabilities), confidence=max(probabilities),
                       sentiment=LABELS[probabilities.index(max(probabilities))])
            notes = []
            if row["confidence"] < UNSURE_BELOW:
                notes.append("Unsure, check by hand")
            if sarc_predictions is not None:
                sarc_prob = sarc_predictions[idx]
                row["sarcasm"] = sarc_prob
                if sarc_prob >= getattr(model, "sarcasm_threshold", 0.5):
                    notes.append("Sarcasm likely")
            row["note"] = "; ".join(notes)
    return pd.DataFrame(rows)


def many_comments(model):
    st.write(f"Upload a CSV file with one comment per row, up to {MAX_ROWS:,} rows.")
    upload = st.file_uploader("CSV file", type="csv")
    if upload is None:
        st.session_state.pop("table", None)
        return
    try:
        table = read_csv(upload.getvalue())
    except InputError as error:
        st.error(str(error))
        return

    column = st.selectbox("Which column holds the comments?", table.columns,
                          index=guess_comment_column(table.columns))
    context_column = None
    if getattr(model, "supports_context", False):
        ctx_options = ["(None — comment only)", *table.columns]
        picked_ctx = st.selectbox("Optional post / topic context column", ctx_options, index=0)
        if picked_ctx != ctx_options[0]:
            context_column = picked_ctx
    # st.text, not st.caption: an uploaded comment must not be shown as Markdown links or images.
    st.text(f"First comment: {str(table[column].iloc[0])[:150] or '(empty)'}")
    source = (upload.file_id, column, context_column)
    if st.button(f"Check {len(table):,} comments", type="primary"):
        ctx_series = table[context_column] if context_column else None
        st.session_state.table = (source, classify_table(model, table[column], contexts=ctx_series))
    saved_source, results = st.session_state.get("table", (None, None))
    if saved_source != source:  # nothing yet, or results from another file or column
        return

    done = results[results["sentiment"] != "skipped"]
    skipped = len(results) - len(done)
    if done.empty:
        st.error("None of these rows has a usable comment. Is it the right column?")
    else:
        for box, label in zip(st.columns(3), LABELS):
            count = int((done["sentiment"] == label).sum())
            box.metric(label.title(), f"{count / len(done):.0%}", f"{count:,} comments",
                       delta_color="off", delta_arrow="off", border=True)
    unsure = int((done["confidence"] < UNSURE_BELOW).sum())
    st.write(f"{len(done):,} checked, {unsure:,} of them unsure. {skipped:,} skipped.")

    shown = st.pills("Show", [*LABELS, "skipped"], selection_mode="multi",
                     format_func=str.title, help="Choose none to see everything")
    view = results[results["sentiment"].isin(shown)] if shown else results
    percent = st.column_config.NumberColumn(format="percent")
    col_cfg = {"comment": st.column_config.TextColumn(width="large"),
               "confidence": percent, **{label: percent for label in LABELS}}
    if "sarcasm" in view.columns:
        col_cfg["sarcasm"] = percent
    st.dataframe(view, hide_index=True, width="stretch", column_config=col_cfg)
    st.download_button("Download results", to_csv(results),
                       "sentiment_results.csv", "text/csv")


def about(model):
    config, history = model.results["config"], model.results["history"]
    best = next(row for row in history if row["epoch"] == model.results["best_epoch"])
    st.subheader("How good is it?")
    left, right = st.columns(2)
    test = model.test_results
    macro_f1 = test["macro_f1"] if test else best["val_macro_f1"]
    accuracy = test["accuracy"] if test else best["val_accuracy"]
    source = "test comments the model never saw" if test else "validation comments"
    left.metric("Macro-F1", f"{macro_f1:.2f}", border=True,
                help="Average F1 of the three classes. 1.00 is perfect.")
    right.metric("Accuracy", f"{accuracy:.0%}", border=True)
    extras = []
    if getattr(model, "has_sarcasm_head", False):
        extras.append("sarcasm warning active")
    if getattr(model, "supports_context", False):
        extras.append("optional post context supported")
    temp = getattr(model, "temperature", 1.0)
    if abs(temp - 1.0) > 1e-3:
        extras.append(f"temperature calibrated (T={temp:.2f})")
    extra_text = f" ({', '.join(extras)})" if extras else ""
    st.caption(f"Measured on {source}. Model: {config['name']}, fine-tuned from {config['model']}{extra_text}.")
    if model.results.get("val_post_accuracy"):
        st.caption(
            f"Validation benchmark (n = 828): **{model.results['val_post_accuracy']:.1%} acc / "
            f"{model.results['val_post_macro_f1']:.3f} macro-F1** with post context "
            f"(**{model.results['val_comment_accuracy']:.1%} / {model.results['val_comment_macro_f1']:.3f}** comment-only)."
        )
    if test and test.get("post_context_accuracy"):
        st.caption(
            f"Locked held-out test set (n = 816, 46 unseen posts): "
            f"**{test['post_context_accuracy']:.1%} acc / {test['post_context_macro_f1']:.3f} macro-F1** with post context."
        )
    with st.expander("Research benchmarks (Rounds 1–4 A100 scaling & distillation)"):
        st.dataframe(
            pd.DataFrame([
                {"Tier": "Round 1 Baseline (mDistilBERT)", "Val Acc": "66.4%", "Val Macro-F1": "0.632", "Size": "0.54 GB"},
                {"Tier": "Round 1 Deployed (XLM-T)", "Val Acc": "71.7%", "Val Macro-F1": "0.698", "Size": "1.10 GB"},
                {"Tier": "Round 3 A100 Ensemble (XLM-T + XLM-R-Large)", "Val Acc": "76.0%", "Val Macro-F1": "0.740", "Size": "3.35 GB"},
                {"Tier": "Round 4 Distilled XLM-T Student (Multi-view)", "Val Acc": "74.5%", "Val Macro-F1": "0.730", "Size": "1.10 GB"},
                {"Tier": "Live App: 568M 5-State BGE-M3 (ONNX INT8)", "Val Acc": "75.5%", "Val Macro-F1": "0.736", "Size": "0.57 GB"},
                {"Tier": "2-Model 5-State ONNX INT8 Ensemble (4+ GB RAM)", "Val Acc": "77.1%", "Val Macro-F1": "0.754", "Size": "1.13 GB"},
                {"Tier": "Round 4 4-Family Teacher Ensemble (Comment-only)", "Val Acc": "77.2%", "Val Macro-F1": "0.749", "Size": "~23.4B"},
                {"Tier": "Round 4 4-Family Teacher Ensemble (Context-aware)", "Val Acc": "78.5%", "Val Macro-F1": "0.768", "Size": "~23.4B"},
                {"Tier": "Round 4 Clean-Subset Bayes Ceiling (excl. 6.6% label noise)", "Val Acc": "84.2%", "Val Macro-F1": "—", "Size": "~23.4B"},
            ]),
            hide_index=True,
            width="stretch",
        )
    st.subheader("What it can get wrong")
    st.markdown("""
- **Sarcasm:** praise that is meant as a complaint can be read as positive.
- **Emojis:** they carry little meaning here, because most were damaged in the training data.
- **Other languages and topics:** it learned from Malay and English comments about public
  security in Malaysia, such as floods, protests and the economy.
- **Confidence is not proof:** the model can be confident and wrong.
""")
    st.subheader("Use it responsibly")
    st.markdown("""
- Use it to see overall patterns, not to judge, report or punish a person for a comment.
- Have someone read the comments behind any important decision.
- Do not paste private information. If you opened this app from a web link, your comments are sent
  to the server that runs it. The app does not save them.
""")
    st.caption("Training data: Md Suhaimin and Ahmad Hijazi, 2024, Zenodo, "
               "doi:10.5281/zenodo.11642494 (CC BY 4.0).")


st.set_page_config("Malay-English comment sentiment", page_icon=":material/forum:")
st.html(STYLE)
st.title("How do people feel about it?")
st.write("Sort public comments in Malay, English or a mix of both into negative, neutral and positive.")
sentiment_model = get_model()
if getattr(sentiment_model, "supports_context", False):
    banner = getattr(sentiment_model, "backend_banner", "5-State ONNX INT8 Model")
    st.caption(f"⚡ **Active backend:** {banner} · Optional Post Context & Sarcasm Detection ON")
one, many, info = st.tabs(["One comment", "Many comments", "About the model"])
with one:
    single_comment(sentiment_model)
with many:
    many_comments(sentiment_model)
with info:
    about(sentiment_model)
