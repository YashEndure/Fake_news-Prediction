import joblib
import streamlit as st
from tensorflow.keras.models import load_model
from tensorflow.keras.preprocessing.sequence import pad_sequences
import re
tokenizer =joblib.load("tokenizer.pkl")
model = load_model("lstm_model.keras")
max_len = 200

def preprocess_text(text):
    text = text.lower()
    text = re.sub(r'https?://\S+|www\.\S+', '', text)
    text = re.sub(r'<.*?>', '', text)
    text = re.sub(r'[^\w\s]', '', text)
    text = re.sub(r'\d', '', text)
    text = re.sub(r'\n', ' ', text)
    return text.strip()



st.title("Fake News Detector📰")
st.write("Enter news to detect if it is fake or real: ")
news_input = st.text_area("News Article:", "") 

if st.button("Check news"):
    if news_input.strip():
        clean_text = preprocess_text(news_input)
        seq = tokenizer.texts_to_sequences([clean_text])
        pad_seq = pad_sequences(seq, maxlen=max_len)
        pred = model.predict(pad_seq)[0][0]
        label = 1 if pred > 0.5 else 0
        if label == 1:
            st.success("It is a Genuine news")  
        else:
            st.error("It is a fake news")
        
    else:
        st.warning("Please enter some valid input!")