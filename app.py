import streamlit as st
import pickle
import re
import string
import nltk
from nltk.corpus import stopwords
from nltk.stem import WordNetLemmatizer

# ── Download NLTK data (runs once on Streamlit Cloud) ────────
nltk.download("stopwords", quiet=True)
nltk.download("wordnet", quiet=True)
nltk.download("omw-1.4", quiet=True)

# ── Page configuration ────────────────────────────────────────
st.set_page_config(
    page_title="Customer Voice Intelligence",
    page_icon="🛍️",
    layout="centered"
)

# ── Load model and vectorizer (cached so it loads only once) ─
@st.cache_resource
def load_model():
    with open("model.pkl", "rb") as f:
        model = pickle.load(f)
    with open("vectorizer.pkl", "rb") as f:
        vectorizer = pickle.load(f)
    return model, vectorizer

model, vectorizer = load_model()

# ── Text cleaning function (same as Stage 1) ──────────────────
STOPWORDS = set(stopwords.words("english"))
KEEP_WORDS = {"no", "not", "nor", "never", "neither",
              "without", "hardly", "barely"}
STOPWORDS -= KEEP_WORDS
LEMMATIZER = WordNetLemmatizer()

def clean_text(text):
    text = text.lower()
    text = re.sub(r"http\S+|www\S+", "", text)
    text = re.sub(r"<.*?>", "", text)
    contractions = {
        "won't": "will not", "can't": "cannot", "n't": " not",
        "'re": " are", "'s": " is", "'d": " would",
        "'ll": " will", "'ve": " have", "'m": " am"
    }
    for pat, rep in contractions.items():
        text = text.replace(pat, rep)
    text = re.sub(r"[%s]" % re.escape(string.punctuation), " ", text)
    text = re.sub(r"\d+", "", text)
    text = re.sub(r"\s+", " ", text).strip()
    tokens = [LEMMATIZER.lemmatize(t) for t in text.split()
              if t not in STOPWORDS and len(t) > 1]
    return " ".join(tokens)

# ── Page header ────────────────────────────────────────────────
st.title("🛍️ Customer Voice Intelligence")
st.markdown("### Sentiment Analysis for Fashion Reviews")
st.markdown(
    "Type or paste a customer review below to instantly predict "
    "its sentiment using NLP and Machine Learning."
)
st.divider()

# ── Input box ──────────────────────────────────────────────────
review_text = st.text_area(
    "Enter a customer review:",
    placeholder="e.g. The quality is excellent, but the size was completely wrong...",
    height=120
)

col1, col2 = st.columns([1, 4])
with col1:
    predict_btn = st.button("🔍 Predict Sentiment", type="primary")

# ── Prediction logic ──────────────────────────────────────────
if predict_btn:
    if review_text.strip() == "":
        st.warning("Please enter a review first.")
    else:
        cleaned = clean_text(review_text)
        vectorized = vectorizer.transform([cleaned])
        prediction = model.predict(vectorized)[0]
        probabilities = model.predict_proba(vectorized)[0]
        confidence = max(probabilities) * 100

        st.divider()

        # Display result with color coding
        if prediction == "Positive":
            st.success(f"### Sentiment: 😊 {prediction}")
        elif prediction == "Negative":
            st.error(f"### Sentiment: 😞 {prediction}")
        else:
            st.info(f"### Sentiment: 😐 {prediction}")

        st.metric("Confidence", f"{confidence:.1f}%")

        # Show probability breakdown
        st.markdown("**Probability breakdown:**")
        prob_dict = dict(zip(model.classes_, probabilities))
        for label in ["Positive", "Neutral", "Negative"]:
            if label in prob_dict:
                st.progress(prob_dict[label], text=f"{label}: {prob_dict[label]*100:.1f}%")

        # Show cleaned text used by model
        with st.expander("See how the model processed your review"):
            st.write("**Original review:**")
            st.write(review_text)
            st.write("**Cleaned text fed to the model:**")
            st.code(cleaned)

# ── Sidebar with project info ──────────────────────────────────
with st.sidebar:
    st.header("About this project")
    st.markdown("""
    **Customer Voice Intelligence System**

    This app uses a Logistic Regression model trained on
    23,486 women's clothing reviews to classify sentiment as:
    - 😊 Positive
    - 😐 Neutral
    - 😞 Negative

    **Model accuracy:** 82.24%

    **Pipeline:**
    1. Text preprocessing (cleaning, lemmatization)
    2. TF-IDF vectorisation
    3. Logistic Regression classification
    """)
    st.divider()
    st.caption("Built as part of the NLP Customer Voice Intelligence project")
