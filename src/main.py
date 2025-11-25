import streamlit as st
import numpy as np
import joblib
from PIL import Image
model = joblib.load("src/digits_dt_model.joblib")
st.title("Digit Recognition App")
st.write("Upload an 8x8 grayscale image of digit (0-9).")
uploaded_file = st.file_uploader("Upload Image", type=["png","jpg","jpeg"])
if uploaded_file is not None:
    img=Image.open(uploaded_file).convert("L")
    st.image(img, caption="Uploaded Image", width=200)
    img = img.resize((8,8))
    img_array = np.array(img)
    img_array = (img_array/16).astype(np.float32)
    img_flatten = img_array.flatten().reshape(1,-1)
    pred = model.predict(img_flatten)[0]
    st.success(f"Predicted Digit: **{pred}**")