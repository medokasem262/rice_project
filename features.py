import glob
import cv2
import numpy as np
import pandas as pd
from edge_detection import get_contours

def extract_features(image):
    features = []
    for c in get_contours(image):
        area = cv2.contourArea(c)
        perimeter = cv2.arcLength(c, True)
        hull = cv2.convexHull(c)
        solidity = area / cv2.contourArea(hull)

        (w, h) = cv2.minAreaRect(c)[1]
        length = max(w, h)
        width = min(w, h)

        # Hu Moments: سبع أرقام بتوصف الشكل، واللوغاريتم عشان الأرقام صغيرة جدًا
        hu = cv2.HuMoments(cv2.moments(c)).flatten()
        hu = -np.sign(hu) * np.log10(np.abs(hu) + 1e-30)

        row = {
            "area": area,
            "perimeter": perimeter,
            "length": length,
            "width": width,
            "aspect_ratio": length / width,
            "solidity": solidity,
        }
        for i, value in enumerate(hu, 1):
            row[f"hu{i}"] = value
        features.append(row)

    return features


if __name__ == "__main__":
    labels = ["Arborio", "Basmati", "Ipsala", "Jasmine", "Karacadag"]
    rows = []

    for label in labels:
        print("Processing:", label)
        for path in glob.glob(f"sample_data/{label}/*.jpg"):
            image = cv2.imread(path)
            for grain in extract_features(image):
                grain["label"] = label
                rows.append(grain)

    df = pd.DataFrame(rows)
    df.to_csv("features.csv", index=False)
    print(df["label"].value_counts())