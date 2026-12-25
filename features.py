import cv2
import numpy as np
import pandas as pd
from pathlib import Path
from preprocessing import preprocess


def extract_features(image):
    _, mask = preprocess(image)
    kernel = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (3, 3))
    mask = cv2.morphologyEx(mask, cv2.MORPH_OPEN, kernel)      # نشيل النقط الصغيرة
    contours, _ = cv2.findContours(mask, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)

    grains = []
    for contour in contours:                                   # حدود كل حباية
        area = cv2.contourArea(contour)
        if area < 100:                                         # مش حباية
            continue
        _, (w, h), _ = cv2.minAreaRect(contour)                # أصغر مستطيل حواليها
        length, width = max(w, h), min(w, h)
        hu = cv2.HuMoments(cv2.moments(contour)).flatten()
        hu = -np.sign(hu) * np.log10(np.abs(hu) + 1e-30)       # نصغّر مدى الأرقام

        grain = {
            "area": area,
            "perimeter": cv2.arcLength(contour, True),
            "length": length,
            "width": width,
            "aspect_ratio": length / width,
            "solidity": area / cv2.contourArea(cv2.convexHull(contour)),
        }
        for i, value in enumerate(hu, 1):
            grain[f"hu{i}"] = value
        grains.append(grain)
    return grains


if __name__ == "__main__":
    rows = []
    for path in sorted(Path("sample_data").glob("*/*.jpg")):
        for grain in extract_features(cv2.imread(str(path))):
            grain["label"] = path.parent.name                  # النوع = اسم الفولدر
            rows.append(grain)
    data = pd.DataFrame(rows)
    data.to_csv("features.csv", index=False)
    print(data["label"].value_counts())