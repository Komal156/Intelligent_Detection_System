import streamlit as st
import numpy as np
import pandas as pd
import librosa
import librosa.display
import joblib
import tensorflow as tf
import matplotlib.pyplot as plt
import os

# --- 1. PAGE CONFIGURATION ---
st.set_page_config(
    page_title="AI-2002 | DeepDetect Pro",
    page_icon="🧠",
    layout="wide",
    initial_sidebar_state="expanded"
)

# --- 2. CUSTOM CSS (The "Pro" Look) ---
st.markdown("""
<style>
    /* Main Background */
    .stApp {
        background: linear-gradient(to right, #0f2027, #203a43, #2c5364);
        color: white;
    }
    
    /* Sidebar Styling */
    [data-testid="stSidebar"] {
        background-color: #111;
        border-right: 1px solid #333;
    }
    
    /* Card Styling */
    .css-card {
        background-color: rgba(255, 255, 255, 0.05);
        border-radius: 15px;
        padding: 20px;
        border: 1px solid rgba(255, 255, 255, 0.1);
        backdrop-filter: blur(10px);
        margin-bottom: 20px;
    }
    
    /* Buttons */
    .stButton>button {
        background: linear-gradient(45deg, #FF416C, #FF4B2B);
        color: white;
        border: none;
        border-radius: 25px;
        padding: 10px 25px;
        font-weight: bold;
        transition: all 0.3s ease;
        width: 100%;
    }
    .stButton>button:hover {
        transform: scale(1.05);
        box-shadow: 0 5px 15px rgba(255, 75, 43, 0.4);
    }
    
    /* Headers */
    h1, h2, h3 {
        font-family: 'Helvetica Neue', sans-serif;
        font-weight: 700;
        color: #fff;
    }
    
    /* Defect Chips */
    .defect-chip {
        display: inline-block;
        padding: 5px 15px;
        margin: 5px;
        border-radius: 20px;
        background: #00c6ff; /* fallback for old browsers */
        background: -webkit-linear-gradient(to right, #0072ff, #00c6ff);
        background: linear-gradient(to right, #0072ff, #00c6ff);
        color: white;
        font-weight: bold;
        font-size: 0.9em;
        box-shadow: 0 2px 5px rgba(0,0,0,0.2);
    }
</style>
""", unsafe_allow_html=True)

# --- 3. HELPER FUNCTIONS ---

@st.cache_resource
def load_audio_models():
    """Load all Audio models and the scaler"""
    scaler = joblib.load("saved_models/scaler_audio.pkl")
    models = {
        "Logistic Regression": joblib.load("saved_models/lr_audio.pkl"),
        "SVM": joblib.load("saved_models/svm_audio.pkl"),
        "Perceptron": joblib.load("saved_models/perc_audio.pkl"),
        "DNN": tf.keras.models.load_model("saved_models/dnn_audio.h5")
    }
    return scaler, models

@st.cache_resource
def load_defect_models():
    """Load all Defect models and the vectorizer"""
    vectorizer = joblib.load("saved_models/tfidf_vectorizer.pkl")
    labels = joblib.load("saved_models/label_columns.pkl")
    models = {
        "Logistic Regression": joblib.load("saved_models/lr_defect.pkl"),
        "SVM": joblib.load("saved_models/svm_defect.pkl"),
        "Perceptron (Online)": joblib.load("saved_models/perc_defect_list.pkl"),
        "DNN": tf.keras.models.load_model("saved_models/dnn_defect.h5")
    }
    return vectorizer, models, labels

def extract_audio_features(uploaded_file, scaler):
    """Process uploaded audio to MFCCs"""
    audio, sample_rate = librosa.load(uploaded_file, sr=16000, duration=3.0)
    target_length = 16000 * 3
    if len(audio) >= target_length:
        audio = audio[:target_length]
    else:
        padding = target_length - len(audio)
        audio = np.pad(audio, (0, padding), mode='constant')
    mfcc = librosa.feature.mfcc(y=audio, sr=16000, n_mfcc=40)
    mfcc_flat = mfcc.flatten().reshape(1, -1)
    return scaler.transform(mfcc_flat), mfcc, audio, sample_rate

# --- 4. SIDEBAR ---
with st.sidebar:
    st.image("https://cdn-icons-png.flaticon.com/512/4712/4712035.png", width=80)
    st.title("AI Pipeline")
    st.markdown("---")
    task = st.radio("Select Module", ["🎙️ Deepfake Audio", "💻 Software Defects"])
    st.markdown("---")
    
    st.markdown("### ⚙️ Model Settings")
    if task == "🎙️ Deepfake Audio":
        if os.path.exists("saved_models/scaler_audio.pkl"):
            scaler, audio_models = load_audio_models()
            model_name = st.selectbox("Classifier", list(audio_models.keys()))
        else:
            st.error("⚠️ Models missing!")
            audio_models = {}
            model_name = None
    else:
        if os.path.exists("saved_models/tfidf_vectorizer.pkl"):
            vectorizer, defect_models, labels = load_defect_models()
            model_name = st.selectbox("Classifier", list(defect_models.keys()))
        else:
            st.error("⚠️ Models missing!")
            defect_models = {}
            model_name = None

    st.markdown("---")
    st.info("Developed by [Komal Shehzadi] for FAST NUCES.")

# --- 5. MAIN CONTENT ---

# --- Header Section ---
col1, col2 = st.columns([3, 1])
with col1:
    st.title("Intelligent Detection System")
    st.markdown("*Advanced Machine Learning Pipeline for Security & Code Quality*")
with col2:
    if task == "🎙️ Deepfake Audio":
        st.metric(label="System Status", value="Online", delta="Ready")
    else:
        st.metric(label="Text Engine", value="Active", delta="NLP Ready")

st.markdown("<div style='height: 20px;'></div>", unsafe_allow_html=True)

# --- TASK 1: AUDIO ---
if task == "🎙️ Deepfake Audio":
    
    # Layout: Left for Upload/Input, Right for Visualization/Result
    col_left, col_right = st.columns([1, 1])
    
    with col_left:
        st.markdown('<div class="css-card"><h3>📂 Input Source</h3>', unsafe_allow_html=True)
        uploaded_file = st.file_uploader("Drop your Urdu Audio Clip here (.wav, .mp3)", type=["wav", "mp3"])
        st.markdown("</div>", unsafe_allow_html=True)
        
        if uploaded_file is not None:
            st.audio(uploaded_file, format='audio/wav')

    with col_right:
        st.markdown('<div class="css-card"><h3>📊 Analysis Dashboard</h3>', unsafe_allow_html=True)
        
        if uploaded_file is not None and model_name:
            if st.button("🚀 Analyze Audio Pattern"):
                with st.spinner("Extracting MFCCs & Running Inference..."):
                    try:
                        # Process
                        X_input, mfcc_viz, audio_viz, sr_viz = extract_audio_features(uploaded_file, scaler)
                        model = audio_models[model_name]
                        
                        # Prediction Logic
                        if model_name == "DNN":
                            prob = model.predict(X_input)[0][0]
                            pred = 1 if prob > 0.5 else 0
                            confidence = prob if pred == 1 else 1 - prob
                        else:
                            pred = model.predict(X_input)[0]
                            if hasattr(model, "predict_proba"):
                                prob = model.predict_proba(X_input)[0][1]
                                confidence = prob if pred == 1 else 1 - prob
                            else:
                                confidence = 0.0

                        # --- VISUALIZATION (Matplotlib) ---
                        fig, ax = plt.subplots(figsize=(10, 3))
                        img = librosa.display.specshow(mfcc_viz, x_axis='time', ax=ax, cmap='coolwarm')
                        fig.colorbar(img, ax=ax)
                        ax.set(title='MFCC Features (Model Input)')
                        st.pyplot(fig)
                        
                        # --- RESULTS ---
                        st.markdown("---")
                        if pred == 1:
                            st.error(f"⚠️ DETECTED: DEEPFAKE")
                            st.markdown(f"**Confidence:** {confidence*100:.2f}%")
                            st.progress(float(confidence))
                        else:
                            st.success(f"✅ VERIFIED: BONAFIDE (REAL)")
                            st.markdown(f"**Confidence:** {confidence*100:.2f}%")
                            st.progress(float(confidence))
                            
                    except Exception as e:
                        st.error(f"Error: {e}")
            else:
                st.info("Waiting for analysis command...")
        else:
            st.info("Please upload a file to view analysis.")
        st.markdown("</div>", unsafe_allow_html=True)

# --- TASK 2: DEFECTS ---
elif task == "💻 Software Defects":
    
    st.markdown('<div class="css-card">', unsafe_allow_html=True)
    st.subheader("📝 Defect Report Analysis")
    text_input = st.text_area("", height=150, placeholder="Paste your bug report, JIRA ticket, or GitHub issue description here...")
    
    col_act1, col_act2, col_act3 = st.columns([1, 2, 1])
    with col_act2:
        analyze_btn = st.button("🔍 Predict Defect Categories")
    st.markdown('</div>', unsafe_allow_html=True)
    
    if analyze_btn and text_input:
        st.markdown("### 🏷️ Prediction Results")
        with st.spinner("Parsing text and matching patterns..."):
            try:
                # Preprocess
                text_clean = text_input.lower()
                X_input = vectorizer.transform([text_clean]).toarray()
                
                model = defect_models[model_name]
                
                # Logic
                if model_name == "DNN":
                    probs = model.predict(X_input)[0]
                    pred_indices = [i for i, p in enumerate(probs) if p > 0.5]
                elif model_name == "Perceptron (Online)":
                    pred_indices = []
                    for idx, p_model in enumerate(model):
                        if p_model.predict(X_input)[0] == 1:
                            pred_indices.append(idx)
                else:
                    preds = model.predict(X_input)[0]
                    pred_indices = [i for i, x in enumerate(preds) if x == 1]
                
                # Render Results
                if not pred_indices:
                    st.success("✨ Good News! No specific defect categories detected. (Or text was too ambiguous)")
                else:
                    # Using columns to display tags
                    st.write("Identified Categories:")
                    html_tags = ""
                    for idx in pred_indices:
                        label_clean = labels[idx].replace("type_", "").replace("_", " ").title()
                        html_tags += f"<span class='defect-chip'>{label_clean}</span>"
                    
                    st.markdown(f"<div>{html_tags}</div>", unsafe_allow_html=True)
                    
                    # Show raw probabilities if DNN
                    if model_name == "DNN":
                        with st.expander("View Probability Distribution"):
                            chart_data = pd.DataFrame({
                                "Label": [l.replace("type_", "") for l in labels],
                                "Probability": probs
                            })
                            st.bar_chart(chart_data.set_index("Label"))

            except Exception as e:
                st.error(f"Analysis failed: {e}")

# Footer
st.markdown("<br><br><br>", unsafe_allow_html=True)
st.markdown("""
<div style="text-align: center; color: #888; font-size: 12px;">
    AI-Artificial Intelligence | Assignment #3 | Fall 2025<br>
    Deployed via Streamlit • Powered by TensorFlow & Scikit-Learn
</div>
""", unsafe_allow_html=True)