import cv2
import numpy as np
import os

os.makedirs("datasets/images", exist_ok=True)
img = np.ones((500, 500, 3), dtype=np.uint8) * 255
cv2.rectangle(img, (100, 80), (400, 450), (0, 0, 255), -1) # Red box
cv2.imwrite("datasets/images/box.jpg", img)
print("Created datasets/images/box.jpg")
