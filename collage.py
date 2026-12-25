import cv2
import numpy as np
import random
from pathlib import Path

tiles = []
for folder in sorted(Path("Rice_Image_Dataset").iterdir()):
    if not folder.is_dir():
        continue
    used = {p.name for p in (Path("sample_data") / folder.name).glob("*.jpg")}
    unused = [p for p in sorted(folder.glob("*.jpg")) if p.name not in used]
    tiles += [cv2.imread(str(p)) for p in random.sample(unused, 4)]

random.shuffle(tiles)
rows = [np.hstack(tiles[i:i + 5]) for i in range(0, 20, 5)]
cv2.imwrite("test.png", np.vstack(rows))
print("done: 4 of each type")