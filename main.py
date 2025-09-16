# app.py
import streamlit as st
import tensorflow as tf
from tensorflow.keras.datasets import imdb
from tensorflow.keras.preprocessing import sequence
from tensorflow.keras.layers import SimpleRNN
import numpy as np
import time

# -----------------------------
# Page Configuration
# -----------------------------
st.set_page_config(
    page_title="Movie Review Sentiment",
    page_icon="🎬", 
    layout="centered",
    initial_sidebar_state="expanded"
)

# -----------------------------
# Custom CSS Styling
# -----------------------------
st.markdown("""
    <style>
    .main-header {
        font-size: 3rem;
        color: #1f77b4;
        text-align: center;
        margin-bottom: 1rem;
    }
    .subheader {
        font-size: 1.5rem;
        color: #2c3e50;
        margin-bottom: 1.5rem;
    }
    .review-box {
        background-color: #f8f9fa;
        border-radius: 10px;
        padding: 20px;
        margin-bottom: 20px;
        border-left: 5px solid #1f77b4;
    }
    .positive-result {
        background-color: #d4edda;
        color: #155724;
        padding: 15px;
        border-radius: 10px;
        margin: 20px 0;
        border-left: 5px solid #28a745;
    }
    .negative-result {
        background-color: #f8d7da;
        color: #721c24;
        padding: 15px;
        border-radius: 10px;
        margin: 20px 0;
        border-left: 5px solid #dc3545;
    }
    .confidence-meter {
        height: 20px;
        background-color: #e9ecef;
        border-radius: 10px;
        margin: 10px 0;
    }
    .confidence-fill {
        height: 100%;
        border-radius: 10px;
        background: linear-gradient(90deg, #dc3545, #ffc107, #28a745);
    }
    .stButton button {
        width: 100%;
        background-color: #1f77b4;
        color: white;
        font-weight: bold;
        border: none;
        padding: 12px 24px;
        border-radius: 8px;
        transition: all 0.3s;
    }
    .stButton button:hover {
        background-color: #1664a1;
        transform: translateY(-2px);
        box-shadow: 0 4px 8px rgba(0,0,0,0.1);
    }
    .footer {
        text-align: center;
        margin-top: 30px;
        color: #6c757d;
        font-size: 0.9rem;
    }
    </style>
""", unsafe_allow_html=True)

# -----------------------------
# Load IMDB word index
# -----------------------------
word_index = imdb.get_word_index()
reverse_word_index = {value: key for (key, value) in word_index.items()}
max_length = 500

# -----------------------------
# Load trained model safely
# -----------------------------
@st.cache_resource
def load_model():
    model = tf.keras.models.load_model(
        "simplernn_model.h5",
        custom_objects={"SimpleRNN": SimpleRNN},
        compile=False
    )
    model.compile(optimizer="adam", loss="binary_crossentropy", metrics=["accuracy"])
    return model

model = load_model()

# -----------------------------
# Helper Functions
# -----------------------------
def preprocess_text(text, max_len=500, max_features=10000):
    words = text.lower().split()
    encoded_review = []
    for word in words:
        index = word_index.get(word, 2) + 3  # default unknown token = 2 + 3
        if index >= max_features:  # clip words beyond vocabulary size
            index = 2  # replace with "unknown"
        encoded_review.append(index)

    padded_review = sequence.pad_sequences([encoded_review], maxlen=max_len)
    return padded_review

def predict_sentiment(review):
    preprocessed_review = preprocess_text(review)
    prediction = model.predict(preprocessed_review, verbose=0)[0][0]
    sentiment = "Positive" if prediction > 0.5 else "Negative"
    return sentiment, float(prediction)

# -----------------------------
# Sidebar
# -----------------------------
with st.sidebar:
    st.title("ℹ️ About")
    st.markdown("""
    This app uses a Simple RNN model trained on the IMDB movie review dataset 
    to predict whether a review is positive or negative.
    
    **How it works:**
    1. Type or paste a movie review in the text area
    2. Click the 'Predict Sentiment' button
    3. See the prediction result with confidence score
    
    The model was trained on 25,000 reviews and tested on another 25,000 reviews,
    achieving approximately 85% accuracy.
    """)
    
    st.markdown("---")
    st.markdown("### 🎯 Examples to try")
    st.markdown("""
    **Positive:** "This movie was absolutely fantastic! The acting was superb and the plot kept me engaged throughout."
    
    **Negative:** "I was very disappointed with this film. The storyline was weak and the characters were poorly developed."
    """)

# -----------------------------
# Main Content
# -----------------------------
st.markdown('<h1 class="main-header">🎬 Movie Review Sentiment Analysis</h1>', unsafe_allow_html=True)
st.markdown('<p class="subheader">Discover if a movie review is positive or negative using AI</p>', unsafe_allow_html=True)

# Input box with improved styling
st.markdown("### ✍️ Your Review")
user_review = st.text_area(
    "Write your movie review here:",
    height=180,
    placeholder="Type or paste your movie review here...",
    label_visibility="collapsed"
)

# Prediction button
col1, col2, col3 = st.columns([1, 2, 1])
with col2:
    predict_btn = st.button("🔮 Predict Sentiment", use_container_width=True)

# Display result with animation
if predict_btn:
    if user_review.strip():
        with st.spinner("Analyzing your review..."):
            # Add a small delay for better UX
            time.sleep(1)
            sentiment, score = predict_sentiment(user_review)
            
            # Display result with appropriate styling
            if sentiment == "Positive":
                st.markdown(f"""
                <div class="positive-result">
                    <h3>😊 Positive Review!</h3>
                    <p>The model predicts this review is <strong>positive</strong> with {score*100:.2f}% confidence</p>
                </div>
                """, unsafe_allow_html=True)
            else:
                st.markdown(f"""
                <div class="negative-result">
                    <h3>😞 Negative Review</h3>
                    <p>The model predicts this review is <strong>negative</strong> with {(1-score)*100:.2f}% confidence</p>
                </div>
                """, unsafe_allow_html=True)
            
            # Confidence visualization
            st.markdown("#### Confidence Level")
            
            # Create a visual meter for confidence
            confidence_value = score if sentiment == "Positive" else 1 - score
            st.markdown(f"""
            <div class="confidence-meter">
                <div class="confidence-fill" style="width: {confidence_value*100}%"></div>
            </div>
            <p style="text-align: center; margin-top: 5px;">
                <strong>{confidence_value*100:.2f}%</strong> confidence in this prediction
            </p>
            """, unsafe_allow_html=True)
            
            # Additional information
            with st.expander("Review Details"):
                st.markdown(f"**Review Length:** {len(user_review.split())} words")
                st.markdown(f"**Raw Prediction Score:** {score:.6f}")
                
    else:
        st.warning("⚠️ Please enter a review before predicting.")

# Footer
st.markdown("---")
st.markdown('<div class="footer">Built with ❤️ using Streamlit & TensorFlow</div>', unsafe_allow_html=True)