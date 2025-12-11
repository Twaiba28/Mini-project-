#!/usr/bin/env python
# coding: utf-8

# In[1]:


import streamlit as st
import joblib
import re
import numpy as np
from scipy.sparse import hstack, csr_matrix

# -------------------------------
# Load Model Artifacts
# -------------------------------
model = joblib.load("model_artifacts/model.joblib")
tfidf = joblib.load("model_artifacts/tfidf.joblib")
scaler = joblib.load("model_artifacts/scaler.joblib")

# -------------------------------
# Feature Extraction
# -------------------------------
ip_regex = re.compile(r"(?:\d{1,3}\.){3}\d{1,3}")

def extract_lexical_features(urls):
    features = []
    for u in urls:
        length = len(u)
        digits = sum(c.isdigit() for c in u)
        hyphens = u.count('-')
        q = u.count('?')
        eq = u.count('=')
        dots = u.count('.')
        has_ip = 1 if ip_regex.search(u) else 0

        features.append([length, digits, hyphens, q, eq, dots, has_ip])
    return np.array(features)

def predict_url(url):
    url = url.lower().strip()
    
    # Lexical features
    lex = extract_lexical_features([url])
    lex_scaled = scaler.transform(lex)

    # TF-IDF
    tfidf_vec = tfidf.transform([url])

    # Combine
    X_input = hstack([tfidf_vec, csr_matrix(lex_scaled)])

    prob = model.predict_proba(X_input)[0][1]
    pred = 1 if prob >= 0.60 else 0

    return pred, prob


# -------------------------------
# Streamlit UI
# -------------------------------
st.set_page_config(page_title="Fake Link Detection System", layout="centered")

st.title("🛡 AI Powered Fake Link Detection System")
st.write("Enter any URL below to check whether it is *Malicious or Safe*.")

# Input box
url = st.text_input("Enter URL")

if st.button("Check URL"):
    if url.strip() == "":
        st.warning("Please enter a URL!")
    else:
        pred, prob = predict_url(url)

        st.subheader("🔍 Result:")
        if pred == 1:
            st.error(f"❌ Malicious URL Detected!\n\n*Risk Probability:* {prob:.4f}")
        else:
            st.success(f"✅ Safe/Benign URL\n\n*Risk Probability:* {prob:.4f}")

        # Interpretation
        st.markdown("---")
        st.subheader("📌 Interpretation:")
        if prob >= 0.7:
            st.write("🔴 *High Risk!* Avoid opening this link.")
        elif prob >= 0.4:
            st.write("🟠 *Suspicious!* Double-check the website before interacting.")
        else:
            st.write("🟢 *Likely safe*, but be cautious with unknown websites.")

st.markdown("---")
st.caption("Developed for Mini Project Review-2 | Fake Link Detection System")


# In[ ]:




