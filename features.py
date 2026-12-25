import glob
import cv2
import pandas as pd

# مؤقت لحد ما preprocessing.py يخلص
def preprocess(image):
    gray = cv2.cvtColor(image, cv2.COLOR_BGR2GRAY)
    _, mask = cv2.threshold(gray, 0, 255, cv2.THRESH_BINARY + cv2.THRESH_OTSU)
    return gray, mask


def extract_features(image):
    gray, mask = preprocess(image)
    contours, _ = cv2.findContours(mask, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)

    features = []
    for c in contours:
        area = cv2.contourArea(c)
        if area <= 100:
            continue

        perimeter = cv2.arcLength(c, True)
        hull = cv2.convexHull(c)
        solidity = area / cv2.contourArea(hull)

        (w, h) = cv2.minAreaRect(c)[1]
        length = max(w, h)
        width = min(w, h)

        features.append({
            "area": area,
            "perimeter": perimeter,
            "length": length,
            "width": width,
            "aspect_ratio": length / width,
            "solidity": solidity,
        })

    return features


if __name__ == "__main__":
    labels = ["Arborio", "Basmati", "Ipsala", "Jasmine", "Karacadag"]
    rows = []

    for label in labels:
        print("Processing:", label)
        for path in glob.glob(f"Rice_Image_Dataset/{label}/*.jpg"):
            image = cv2.imread(path)
            for grain in extract_features(image):
                grain["label"] = label
                rows.append(grain)

    df = pd.DataFrame(rows)
    df.to_csv("features.csv", index=False)
    print(df["label"].value_counts())