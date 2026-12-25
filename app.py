import cv2
import joblib
import numpy as np
import pandas as pd
import streamlit as st
from features import extract_features
from preprocessing import preprocess
from edge_detection import detect_edges, get_contours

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
    edges = detect_edges(mask)
    contours = get_contours(image)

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
    st.image(edges, caption="Edges (Canny)")
