import cv2
import numpy as np
import os

# Image locations
before_path = "static/quarry_before.jpg"
after_path = "static/quarry_after.jpg"

# Load satellite images
before = cv2.imread(before_path)
after = cv2.imread(after_path)

if before is None or after is None:
    raise FileNotFoundError(
        "Could not find satellite images. Check filenames in static folder."
    )

# Resize images to the same dimensions
height, width = 600, 600

before = cv2.resize(before, (width, height))
after = cv2.resize(after, (width, height))

# Convert images to grayscale
before_gray = cv2.cvtColor(before, cv2.COLOR_BGR2GRAY)
after_gray = cv2.cvtColor(after, cv2.COLOR_BGR2GRAY)

# Reduce noise
before_blur = cv2.GaussianBlur(before_gray, (5, 5), 0)
after_blur = cv2.GaussianBlur(after_gray, (5, 5), 0)

# Compare the two images
difference = cv2.absdiff(before_blur, after_blur)

# Highlight areas with visible differences
_, change_mask = cv2.threshold(
    difference, 30, 255, cv2.THRESH_BINARY
)

# Remove small noise
kernel = np.ones((5, 5), np.uint8)
change_mask = cv2.morphologyEx(
    change_mask, cv2.MORPH_OPEN, kernel
)

# Save output images
os.makedirs("static", exist_ok=True)

cv2.imwrite("static/change_map.jpg", change_mask)

# Create a red-highlighted comparison
highlight = after.copy()
highlight[change_mask > 0] = [0, 0, 255]

cv2.imwrite("static/change_highlight.jpg", highlight)

print("Change detection completed!")
print("Saved: static/change_map.jpg")
print("Saved: static/change_highlight.jpg")

changed_pixels = np.count_nonzero(change_mask)
total_pixels = change_mask.size

percentage = (changed_pixels / total_pixels) * 100

print(f"Preliminary changed area: {percentage:.2f}%")
print("This is a visual difference estimate, not verified quarry expansion.")