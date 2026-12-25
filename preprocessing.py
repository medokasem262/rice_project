import cv2
import matplotlib.pyplot as plt
from pathlib import Path


def preprocess(image):
    gray = cv2.cvtColor(image, cv2.COLOR_BGR2GRAY)    # رمادي
    blurred = cv2.GaussianBlur(gray, (5, 5), 0)       # تنعيم الشوشرة
    _, mask = cv2.threshold(blurred, 0, 255,          # Otsu
                            cv2.THRESH_BINARY + cv2.THRESH_OTSU)
    return gray, mask


if __name__ == "__main__":
    path = sorted(Path("sample_data/Basmati").glob("*.jpg"))[0]
    gray, mask = preprocess(cv2.imread(str(path)))

    plt.subplot(1, 2, 1)
    plt.imshow(gray, cmap="gray")
    plt.title("Gray")
    plt.subplot(1, 2, 2)
    plt.imshow(mask, cmap="gray")
    plt.title("Mask")
    plt.show()