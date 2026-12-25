import cv2
import joblib
import numpy as np
import pandas as pd
import streamlit as st
from features import extract_features
from preprocessing import preprocess

saved = joblib.load("model.joblib")

st.title("Rice Grain Counter and Classifier")
file = st.file_uploader("Upload a rice image", type=["png", "jpg", "jpeg"])

if file:
    image = cv2.imdecode(np.frombuffer(file.read(), np.uint8), cv2.IMREAD_COLOR)
    grains = extract_features(image)

    if not grains:
        st.warning("No grains found")
        st.stop()

    pred = saved["model"].predict(pd.DataFrame(grains))
    names = [saved["classes"][i] for i in pred]

    # نرقّم الحبوب بنفس ترتيب features.py
    _, mask = preprocess(image)
    kernel = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (3, 3))
    clean = cv2.morphologyEx(mask, cv2.MORPH_OPEN, kernel)
    contours, _ = cv2.findContours(clean, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
    contours = [c for c in contours if cv2.contourArea(c) >= 100]

    result = image.copy()
    for number, contour in enumerate(contours, 1):
        x, y, _, _ = cv2.boundingRect(contour)
        cv2.drawContours(result, [contour], -1, (0, 255, 0), 2)
        cv2.putText(result, str(number), (x, max(y - 5, 15)),
                    cv2.FONT_HERSHEY_SIMPLEX, 0.6, (0, 255, 255), 2)

    st.subheader(f"Total grains: {len(grains)}")
    st.image(result, channels="BGR")
    st.table(pd.Series(names).value_counts())
    st.dataframe(pd.DataFrame({"grain": range(1, len(names) + 1), "type": names}))
    st.image(mask, caption="Mask")