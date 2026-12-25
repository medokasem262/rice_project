import random
import shutil
from pathlib import Path

source = Path("Rice_Image_Dataset")   # الداتا الأصلية
target = Path("sample_data")          # فولدر العينة
random.seed(42)                       # عشان نفس الصور تتاختار كل مرة

for name in ["Arborio", "Basmati", "Ipsala", "Jasmine", "Karacadag"]:
    images = sorted((source / name).glob("*.jpg"))
    (target / name).mkdir(parents=True, exist_ok=True)
    for image in random.sample(images, 2000):
        shutil.copy(image, target / name / image.name)
    print(name, "done")