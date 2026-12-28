"""Streamlit app: Social Media Usage and Emotional Well-Being.
Run:  streamlit run app.py
"""
import joblib
import pandas as pd
import streamlit as st
from train_model import FEATURES, add_features

st.set_page_config(page_title="Social Media & Emotional Well-Being", page_icon="📱")


@st.cache_resource
def load_model():
    return joblib.load("model.pkl")


st.title("📱 Social Media Usage and Emotional Well-Being")
st.write(
    "This app predicts a user's **dominant emotion** (Anger, Anxiety, Boredom, "
    "Happiness, Neutral or Sadness) from their social-media usage pattern. "
    "Model: tuned **Random Forest** (300 trees), trained on the cleaned "
    "training set exactly as in the project notebook."
)

with st.sidebar:
    st.header("Model performance (from MDD report)")
    st.metric("Validation macro F1", "0.810")
    st.metric("Test accuracy", "97.1%")
    st.warning(
        "Honest caveat: the dataset contains many repeated patterns, so the "
        "97.1% test score is inflated. On completely unseen patterns "
        "(grouped cross-validation) accuracy is about **64.3%**. "
        "Treat predictions as indicative, not diagnostic."
    )

st.subheader("Enter usage details")
col1, col2 = st.columns(2)
with col1:
    age = st.number_input("Age", min_value=10, max_value=100, value=25)
    gender = st.selectbox("Gender", ["Female", "Male", "Non-binary"])
    platform = st.selectbox(
        "Platform",
        ["Instagram", "Twitter", "Facebook", "LinkedIn", "Snapchat",
         "Whatsapp", "Telegram"])
    daily_minutes = st.number_input(
        "Daily usage time (minutes)", min_value=0, max_value=1440, value=180)
with col2:
    posts = st.number_input("Posts per day", min_value=0, max_value=100, value=2)
    likes = st.number_input("Likes received per day", min_value=0, max_value=10000, value=50)
    comments = st.number_input("Comments received per day", min_value=0, max_value=5000, value=10)
    messages = st.number_input("Messages sent per day", min_value=0, max_value=10000, value=30)

if st.button("Predict emotion", type="primary"):
    row = pd.DataFrame([{
        "Age": age, "Gender": gender, "Platform": platform,
        "Daily_Usage_Minutes": daily_minutes, "Posts_Per_Day": posts,
        "Likes_Received_Per_Day": likes, "Comments_Received_Per_Day": comments,
        "Messages_Sent_Per_Day": messages,
    }])
    X = add_features(row)[FEATURES]
    model = load_model()
    proba = model.predict_proba(X)[0]
    result = pd.DataFrame({"Emotion": model.classes_, "Probability": proba})
    result = result.sort_values("Probability", ascending=False).reset_index(drop=True)
    st.success(f"Predicted dominant emotion: **{result.loc[0, 'Emotion']}** "
               f"({result.loc[0, 'Probability']:.1%} probability)")
    st.bar_chart(result.set_index("Emotion")["Probability"])
    st.dataframe(result.style.format({"Probability": "{:.1%}"}), hide_index=True)

st.divider()
st.caption("Capstone project by Mahima J. Patel. Full details: "
           "Social_Media_Emotional_Wellbeing_MDD_Report.pdf in this folder. "
           "Retrain anytime with: python train_model.py")
