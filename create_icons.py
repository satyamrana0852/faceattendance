import cv2
import numpy as np

def create_icon(size, filename):
    img = np.zeros((size, size, 3), dtype=np.uint8)
    img[:] = (24, 17, 17)  # #111118 background (BGR format, wait, #111118 is R=17, G=17, B=24)
    
    # Draw a stylized face or circle
    center = (size // 2, size // 2)
    radius = int(size * 0.35)
    cv2.circle(img, center, radius, (248, 108, 124), -1)  # #7c6cf8 accent color (BGR = 248, 108, 124)
    
    cv2.imwrite(f"static/{filename}", img)

create_icon(192, "icon-192.png")
create_icon(512, "icon-512.png")
