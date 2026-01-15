import streamlit as st
import tensorflow as tf
import pickle
import numpy as np

st.set_page_config(
    page_title="Toxicity Comment Classifier",
    layout="centered"
)

st.markdown("""
<style>
    .main {
        background-color: #0f172a;
        color: #f8fafc;
    }
    .stTextInput textarea {
        background-color: #1e293b !important;
        color: #f8fafc !important;
        border: 1px solid #334155 !important;
        border-radius: 8px !important;
    }
    .stButton>button {
        background: linear-gradient(135deg, #6366f1 0%, #4f46e5 100%) !important;
        color: white !important;
        border: none !important;
        padding: 10px 24px !important;
        border-radius: 8px !important;
        font-weight: 600 !important;
        transition: all 0.3s ease !important;
        box-shadow: 0 4px 12px rgba(99, 102, 241, 0.3) !important;
    }
    .stButton>button:hover {
        transform: translateY(-2px) !important;
        box-shadow: 0 6px 20px rgba(99, 102, 241, 0.4) !important;
    }
    .category-card {
        background-color: #1e293b;
        border-radius: 12px;
        padding: 16px;
        margin-bottom: 12px;
        border: 1px solid #334155;
        transition: all 0.3s ease;
    }
    .category-card.flagged {
        border: 1px solid #ef4444;
        box-shadow: 0 0 12px rgba(239, 68, 68, 0.15);
    }
    .card-header {
        display: flex;
        justify-content: space-between;
        align-items: center;
        margin-bottom: 8px;
    }
    .card-title {
        font-size: 1.1rem;
        font-weight: 600;
        color: #e2e8f0;
    }
    .card-prob {
        font-weight: 700;
        color: #cbd5e1;
    }
    .card-prob.flagged {
        color: #ef4444;
    }
    .bar-container {
        background-color: #334155;
        border-radius: 6px;
        height: 12px;
        width: 100%;
        overflow: hidden;
    }
    .bar-fill {
        height: 100%;
        border-radius: 6px;
        transition: width 0.8s cubic-bezier(0.1, 0.8, 0.3, 1);
    }
    .bar-fill.normal {
        background: linear-gradient(90deg, #3b82f6 0%, #60a5fa 100%);
    }
    .bar-fill.flagged {
        background: linear-gradient(90deg, #ef4444 0%, #f87171 100%);
    }
</style>
""", unsafe_allow_html=True)

@st.cache_resource
def load_assets():
    model = tf.keras.models.load_model("models/toxic_model.keras")
    with open("models/vocab.pkl", "rb") as f:
        vocab = pickle.load(f)
    
    vectorizer = tf.keras.layers.TextVectorization(
        max_tokens=200000,
        output_sequence_length=250,
        output_mode="int"
    )
    vectorizer.set_vocabulary(vocab)
    return model, vectorizer

try:
    model, vectorizer = load_assets()
    assets_loaded = True
except Exception as e:
    assets_loaded = False
    st.error("Model files not found. Please run the training pipeline first to save the model.")

st.title("Toxic Comment Classifier")
st.write("Analyze text comments to identify and highlight potential levels of toxicity across six distinct categories.")

user_input = st.text_area("Enter a comment to analyze:", placeholder="Type here...", height=120)

if st.button("Analyze Content") and assets_loaded:
    if not user_input.strip():
        st.warning("Please enter some text before analyzing.")
    else:
        with st.spinner("Evaluating text safety..."):
            vectorized_input = vectorizer([user_input])
            predictions = model.predict(vectorized_input)[0]
        
        labels = ["Toxic", "Severe Toxic", "Obscene", "Threat", "Insult", "Identity Hate"]
        emojis = ["☠️", "🚨", "🔞", "🔪", "💥", "🛑"]
        
        any_flagged = any(p >= 0.5 for p in predictions)
        
        if any_flagged:
            st.error("⚠️ Harmful content detected in the input comment.")
        else:
            st.success("✅ No severe toxicity detected. The comment appears safe.")
            
        st.write("### Category Probability Breakdown")
        
        col1, col2 = st.columns(2)
        
        for i, (label, prob) in enumerate(zip(labels, predictions)):
            emoji = emojis[i]
            is_flagged = prob >= 0.5
            card_class = "category-card flagged" if is_flagged else "category-card"
            prob_class = "card-prob flagged" if is_flagged else "card-prob"
            bar_class = "bar-fill flagged" if is_flagged else "bar-fill normal"
            
            card_html = f"""
            <div class="{card_class}">
                <div class="card-header">
                    <span class="card-title">{emoji} {label}</span>
                    <span class="{prob_class}">{prob*100:.1f}%</span>
                </div>
                <div class="bar-container">
                    <div class="{bar_class}" style="width: {prob*100:.1f}%;"></div>
                </div>
            </div>
            """
            
            with col1 if i % 2 == 0 else col2:
                st.markdown(card_html, unsafe_allow_html=True)
