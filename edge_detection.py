import cv2
from preprocessing import preprocess


def detect_edges(mask):
    # Canny بيطلع حواف الحبوب من الماسك
    edges = cv2.Canny(mask, 100, 200)
    # نقفل أي قطع صغير في الحافة
    kernel = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (3, 3))
    return cv2.morphologyEx(edges, cv2.MORPH_CLOSE, kernel)


def get_contours(image):
    _, mask = preprocess(image)
    # Opening بيشيل النقط الصغيرة من الماسك
    kernel = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (3, 3))
    mask = cv2.morphologyEx(mask, cv2.MORPH_OPEN, kernel)
    # إطار أسود عشان الحباية اللي على طرف الصورة حدودها تتقفل
    mask = cv2.copyMakeBorder(mask, 5, 5, 5, 5, cv2.BORDER_CONSTANT, value=0)
    edges = detect_edges(mask)
    contours, _ = cv2.findContours(edges, cv2.RETR_EXTERNAL,
                                   cv2.CHAIN_APPROX_SIMPLE, offset=(-5, -5))
    # نشيل الشوشرة
    return [c for c in contours if cv2.contourArea(c) > 100]
