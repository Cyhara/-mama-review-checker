import json
import joblib
import streamlit as st

with open("model_card.json", "r") as f:
    card = json.load(f)

version = card.get("version", "1.0.0")

st.set_page_config(page_title="Cyhara Fashion review checker", page_icon="✂️")
st.title("✂️ Cyhara Fashion · review checker")
st.caption(f"Live Model: **v{version}** · Updated {card.get('date', '')}")
st.write("Paste a customer review. The model says if the customer is happy, unhappy or neutral.")

@st.cache_resource
def load_model():
    return joblib.load("sentiment_model.joblib")

model = load_model()

if "review_text" not in st.session_state:
    st.session_state.review_text = ""

col1, col2 = st.columns(2)
with col1:
    if st.button("Example: positive"):
        st.session_state.review_text = "The ankara fitting was neat and delivered on time"
with col2:
    if st.button("Example: complaint"):
        st.session_state.review_text = "The rider was rude and the food was cold"

review = st.text_area(
    "Customer review",
    key="review_text",
    placeholder="e.g. The jollof sweet well well!",
)

if st.button("Check review") and review.strip():
    label = model.predict([review])[0]
    probs = dict(zip(model.classes_, model.predict_proba([review])[0]))
    emoji = {"positive": "😋", "negative": "😞", "neutral": "😐"}[label]
    st.subheader(f"{emoji} {label} ({probs[label]:.0%} sure)")
    st.bar_chart(probs)
    if label == "negative":
        st.warning("Unhappy customer: please reply today.")

st.caption(f"Model v{version} · trained on {card.get('trained_on', 'labelled reviews')}")
