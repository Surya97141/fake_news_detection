"""Streamlit front end for the fake news classifier.

    streamlit run streamlit_app.py
"""

import json
from pathlib import Path

import streamlit as st

from detector import load_model, predict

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

st.set_page_config(page_title="Fake News Detector")
st.title("Fake News Detector")
st.write(
    "Paste the text of a news article and the model estimates whether it reads like the "
    "real or the fake articles it was trained on."
)

load_model()  # load once at start-up so the first click is fast

if "text" not in st.session_state:
    st.session_state.text = ""

cols = st.columns(len(EXAMPLES))
for col, (label, example) in zip(cols, EXAMPLES.items()):
    if col.button(f"Try: {label}", use_container_width=True):
        st.session_state.text = example

text = st.text_area("Article text", key="text", height=220,
                    placeholder="Paste the article here...")

if st.button("Check", type="primary", disabled=not text.strip()):
    try:
        result = predict(text)
    except ValueError as error:
        st.warning(str(error))
    else:
        fake = result["fake_probability"]
        if result["prediction"] == "Fake":
            st.error(f"Looks fake ({fake:.1%} probability)")
        else:
            st.success(f"Looks real ({1 - fake:.1%} probability)")
        st.progress(fake, text=f"Probability fake: {fake:.0%}")
        if len(text.split()) < 50:
            st.caption("Short texts give unreliable results. A full article works best.")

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
