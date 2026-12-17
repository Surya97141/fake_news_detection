"""Streamlit front end for the fake news classifier.

    streamlit run streamlit_app.py
"""

import json
import os
from pathlib import Path

import streamlit as st

import llm
from detector import explain, load_model, predict

METRICS = json.loads((Path(__file__).resolve().parent / "model" / "metrics.json").read_text())

EXAMPLES = {
    "News-agency style": (
        "The U.S. Senate on Tuesday passed a bill to fund the government through December, "
        "averting a shutdown, after lawmakers reached a compromise on disaster aid. The measure "
        "now goes to the House, where leaders said they expected a vote on Thursday."
    ),
    "Viral-blog style": (
        "You won't believe what this senator just said on live TV!!! Watch the video before "
        "they delete it. People are FURIOUS and sharing this everywhere. Featured image via "
        "Twitter."
    ),
}

LLM_COMPARISON_PATH = Path(__file__).resolve().parent / "model" / "llm_comparison.json"
SECOND_OPINIONS_PER_SESSION = 3   # the Groq free tier allows about 100 requests a day in total

st.set_page_config(page_title="Fake News Detector")
st.title("Fake News Detector")
st.write(
    "Paste the text of a news article. A trained classifier estimates whether it reads like "
    "the real or the fake articles it learned from, and shows which words drove that. "
    "You can also ask an LLM for a second opinion."
)

load_model()  # load once at start-up so the first click is fast

# On Community Cloud the key lives in the app's Secrets; llm.py reads the environment.
for name in ("GROQ_API_KEY", "GROQ_MODEL"):
    try:
        if name in st.secrets and not os.environ.get(name):
            os.environ[name] = str(st.secrets[name])
    except FileNotFoundError:  # no secrets file when running locally
        break

for key, default in (("text", ""), ("checked", None), ("opinions_used", 0)):
    st.session_state.setdefault(key, default)

cols = st.columns(len(EXAMPLES))
for col, (label, example) in zip(cols, EXAMPLES.items()):
    if col.button(f"Try: {label}", use_container_width=True):
        st.session_state.text = example

text = st.text_area("Article text", key="text", height=220,
                    placeholder="Paste the article here...")

if st.button("Check", type="primary", disabled=not text.strip()):
    try:
        st.session_state.checked = {"text": text, "result": predict(text),
                                    "words": explain(text), "opinion": None}
    except ValueError as error:
        st.session_state.checked = None
        st.warning(str(error))

checked = st.session_state.checked
if checked and checked["text"] == text:
    result = checked["result"]
    fake = result["fake_probability"]

    st.subheader("Trained classifier")
    if result["prediction"] == "Fake":
        st.error(f"Looks fake ({fake:.1%} probability)")
    else:
        st.success(f"Looks real ({1 - fake:.1%} probability)")
    st.progress(fake, text=f"Probability fake: {fake:.0%}")
    if len(text.split()) < 50:
        st.caption("Short texts give unreliable results. A full article works best.")

    left, right = st.columns(2)
    for column, title, key in ((left, "Words pushing towards fake", "towards_fake"),
                               (right, "Words pushing towards real", "towards_real")):
        column.markdown(f"**{title}**")
        words = checked["words"][key]
        column.markdown("\n".join(f"- `{w}` ({abs(c):.2f})" for w, c in words) or "_none_")

    st.subheader("Second opinion from an LLM")
    if not llm.is_configured():
        st.caption("Not enabled on this deployment (no Groq API key).")
    elif checked["opinion"] is not None:
        opinion = checked["opinion"]
        verdict = opinion["verdict"]
        message = f"{verdict.capitalize()} (confidence {opinion['confidence']:.0%}, {opinion['model']})"
        {"fake": st.error, "real": st.success}.get(verdict, st.info)(message)
        if opinion["red_flags"]:
            st.markdown("**Red flags**\n" + "\n".join(f"- {flag}" for flag in opinion["red_flags"]))
        st.write(opinion["reasoning"])
        agrees = verdict == result["prediction"].lower()
        st.caption("The two agree." if agrees else
                   "The two disagree: one judges writing style, the other the content.")
    else:
        left_over = SECOND_OPINIONS_PER_SESSION - st.session_state.opinions_used
        if st.button(f"Ask {llm.model_name()} ({left_over} left)", disabled=left_over <= 0):
            st.session_state.opinions_used += 1
            with st.spinner("Asking the LLM..."):
                try:
                    checked["opinion"] = llm.second_opinion(text)
                except llm.LLMUnavailable as error:
                    st.warning(str(error))
                else:
                    st.rerun()
        st.caption("The LLM reads the article but can't search the web, so it can't verify "
                   "recent events.")

with st.expander("What this can and can't tell you"):
    st.markdown(
        f"""
The model is TF-IDF features with logistic regression, trained on about 39,000 articles
from the ISOT Fake and Real News dataset (2015–2017). On a held-out test set of
{METRICS["test_size"]:,} articles it reached {METRICS["accuracy"]:.1%} accuracy.

That number says the model is good at telling the two **sources** in this dataset apart.
The real articles are Reuters wire stories and the fake ones come from sites flagged as
unreliable, so the model mostly learns writing style: wire-service phrasing versus
blog-style phrasing. It does **not** check facts. A false story written in a sober news
style can pass as real, and a true story written casually can be flagged as fake.
Use it as a demonstration of text classification, not as a fact-checker.
"""
    )

if LLM_COMPARISON_PATH.exists():
    comparison = json.loads(LLM_COMPARISON_PATH.read_text())
    with st.expander("Head-to-head: trained classifier vs LLM"):
        st.markdown(
            f"""
Both judged the same {comparison["articles"]} held-out test articles (half real, half fake).

| | Trained classifier | {comparison["llm_model"]} |
|---|---|---|
| Accuracy | {comparison["classifier_accuracy"]:.1%} | {comparison["llm_accuracy"]:.1%} |
| Answered "uncertain" | never | {comparison["llm_uncertain_share"]:.1%} |
| Time per article | {comparison["classifier_seconds_per_article"] * 1000:.1f} ms | {comparison["llm_seconds_per_article"]:.1f} s |

They agreed on {comparison["agreement"]:.0%} of the articles. "Uncertain" counts as wrong
in the LLM's accuracy.
"""
        )
