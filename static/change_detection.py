import cv2
import json
import numpy as np
import os

# -----------------------------------------
# 1. FILE PATHS AND SETTINGS
# -----------------------------------------

before_path = "static/quarry_before.jpg"
after_path = "static/quarry_after.jpg"

candidate_folder = "static/candidates"

# Extra surrounding area around each candidate
PADDING = 60

os.makedirs("static", exist_ok=True)
os.makedirs(candidate_folder, exist_ok=True)

# -----------------------------------------
# 2. LOAD SATELLITE IMAGES
# -----------------------------------------

before = cv2.imread(before_path)
after = cv2.imread(after_path)

if before is None or after is None:
    raise FileNotFoundError(
        "Satellite images not found. Check filenames "
        "inside the static folder."
    )

height, width = before.shape[:2]

if after.shape[:2] != (height, width):
    after = cv2.resize(after, (width, height))

print("Satellite images loaded successfully!")

# -----------------------------------------
# 3. CLEAR OLD CANDIDATE IMAGES
# -----------------------------------------

for filename in os.listdir(candidate_folder):
    if filename.lower().endswith((".jpg", ".jpeg", ".png")):
        os.remove(os.path.join(candidate_folder, filename))

# -----------------------------------------
# 4. IMAGE ALIGNMENT
# -----------------------------------------

before_gray = cv2.cvtColor(before, cv2.COLOR_BGR2GRAY)
after_gray = cv2.cvtColor(after, cv2.COLOR_BGR2GRAY)

clahe = cv2.createCLAHE(
    clipLimit=2.0,
    tileGridSize=(8, 8)
)

before_match = clahe.apply(before_gray)
after_match = clahe.apply(after_gray)

before_match = cv2.GaussianBlur(
    before_match, (5, 5), 0
)

after_match = cv2.GaussianBlur(
    after_match, (5, 5), 0
)

warp_matrix = np.eye(2, 3, dtype=np.float32)

criteria = (
    cv2.TERM_CRITERIA_EPS |
    cv2.TERM_CRITERIA_COUNT,
    500,
    1e-6
)

try:
    correlation, warp_matrix = cv2.findTransformECC(
        before_match,
        after_match,
        warp_matrix,
        cv2.MOTION_AFFINE,
        criteria
    )

    print("Image alignment completed!")
    print("Alignment correlation:", round(correlation, 4))

except cv2.error:
    raise RuntimeError(
        "Image alignment failed. Check whether both images "
        "cover the same geographical area."
    )

# Align later image to earlier image
after_aligned = cv2.warpAffine(
    after,
    warp_matrix,
    (width, height),
    flags=cv2.INTER_LINEAR | cv2.WARP_INVERSE_MAP,
    borderMode=cv2.BORDER_CONSTANT,
    borderValue=(0, 0, 0)
)

cv2.imwrite("static/aligned_after.jpg", after_aligned)

# -----------------------------------------
# 5. VALID PIXEL MASK
# -----------------------------------------

valid_mask = cv2.warpAffine(
    np.full((height, width), 255, dtype=np.uint8),
    warp_matrix,
    (width, height),
    flags=cv2.INTER_NEAREST | cv2.WARP_INVERSE_MAP,
    borderMode=cv2.BORDER_CONSTANT,
    borderValue=0
)

# -----------------------------------------
# 6. BRIGHTNESS NORMALIZATION
# -----------------------------------------

before_lab = cv2.cvtColor(before, cv2.COLOR_BGR2LAB)
after_lab = cv2.cvtColor(after_aligned, cv2.COLOR_BGR2LAB)

before_lab[:, :, 0] = clahe.apply(before_lab[:, :, 0])
after_lab[:, :, 0] = clahe.apply(after_lab[:, :, 0])

# -----------------------------------------
# 7. COLOUR DIFFERENCE ANALYSIS
# -----------------------------------------

difference = cv2.absdiff(before_lab, after_lab)

difference_score = np.mean(
    difference.astype(np.float32),
    axis=2
)

change_mask = np.zeros(
    (height, width),
    dtype=np.uint8
)

change_mask[difference_score > 18] = 255

# -----------------------------------------
# 8. SUPPRESS DARK-GREEN AREAS
# -----------------------------------------

before_hsv = cv2.cvtColor(before, cv2.COLOR_BGR2HSV)
after_hsv = cv2.cvtColor(after_aligned, cv2.COLOR_BGR2HSV)

before_green = cv2.inRange(
    before_hsv,
    np.array([30, 45, 0]),
    np.array([100, 255, 160])
)

after_green = cv2.inRange(
    after_hsv,
    np.array([30, 45, 0]),
    np.array([100, 255, 160])
)

green_mask = cv2.bitwise_or(before_green, after_green)

change_mask[green_mask > 0] = 0
change_mask[valid_mask == 0] = 0

# -----------------------------------------
# 9. REMOVE SMALL NOISE
# -----------------------------------------

kernel = np.ones((5, 5), np.uint8)

change_mask = cv2.morphologyEx(
    change_mask,
    cv2.MORPH_OPEN,
    kernel
)

change_mask = cv2.morphologyEx(
    change_mask,
    cv2.MORPH_CLOSE,
    kernel
)

# -----------------------------------------
# 10. FIND CANDIDATE REGIONS
# -----------------------------------------

contours, _ = cv2.findContours(
    change_mask,
    cv2.RETR_EXTERNAL,
    cv2.CHAIN_APPROX_SIMPLE
)

highlight = after_aligned.copy()

candidate_count = 0
candidate_regions = []

for contour in contours:

    area = cv2.contourArea(contour)

    if area < 100:
        continue

    x, y, w, h = cv2.boundingRect(contour)

    candidate_count += 1

    # -------------------------------------
    # 11. ADD PADDING AROUND CANDIDATE
    # -------------------------------------

    x1 = max(0, x - PADDING)
    y1 = max(0, y - PADDING)

    x2 = min(width, x + w + PADDING)
    y2 = min(height, y + h + PADDING)

    # Crop the same location from both images
    before_crop = before[y1:y2, x1:x2]
    after_crop = after_aligned[y1:y2, x1:x2]

    # -------------------------------------
    # 12. SAVE BEFORE AND AFTER CROPS
    # -------------------------------------

    before_filename = (
        f"before_candidate_{candidate_count}.jpg"
    )

    after_filename = (
        f"candidate_{candidate_count}.jpg"
    )

    cv2.imwrite(
        os.path.join(candidate_folder, before_filename),
        before_crop
    )

    cv2.imwrite(
        os.path.join(candidate_folder, after_filename),
        after_crop
    )

    # -------------------------------------
    # 13. STORE CANDIDATE INFORMATION
    # -------------------------------------

    candidate_regions.append({
        "id": candidate_count,
        "x": int(x),
        "y": int(y),
        "width": int(w),
        "height": int(h),
        "area_pixels": int(area),
        "status": "Pending Verification",
        "image": after_filename,
        "before_image": before_filename
    })

    # Draw rectangle on full image
    cv2.rectangle(
        highlight,
        (x, y),
        (x + w, y + h),
        (0, 0, 255),
        2
    )

    # Add candidate number
    cv2.putText(
        highlight,
        str(candidate_count),
        (x, max(20, y - 5)),
        cv2.FONT_HERSHEY_SIMPLEX,
        0.6,
        (0, 0, 255),
        2
    )

# -----------------------------------------
# 14. SAVE OUTPUT IMAGES
# -----------------------------------------

cv2.imwrite("static/change_map.jpg", change_mask)
cv2.imwrite("static/change_highlight.jpg", highlight)

print("Saved aligned image.")
print("Saved change detection map.")
print("Saved highlighted candidate image.")

# -----------------------------------------
# 15. CALCULATE VISUAL DIFFERENCE
# -----------------------------------------

valid_pixels = valid_mask > 0

total_pixels = np.count_nonzero(valid_pixels)

changed_pixels = np.count_nonzero(
    (change_mask > 0) & valid_pixels
)

if total_pixels > 0:
    percentage = (changed_pixels / total_pixels) * 100
else:
    percentage = 0

# -----------------------------------------
# 16. SAVE RESULTS TO JSON
# -----------------------------------------

results = {
    "candidate_count": candidate_count,
    "visual_difference": round(percentage, 2),
    "verification_status": "Pending Verification",
    "candidates": candidate_regions
}

with open(
    "static/detection_results.json",
    "w"
) as file:
    json.dump(results, file, indent=4)

# -----------------------------------------
# 17. DISPLAY RESULTS
# -----------------------------------------

print("\nQUARRY WATCH AI - ANALYSIS RESULTS")
print("-----------------------------------")

print("Image alignment completed")
print("Candidate change regions:", candidate_count)

print(
    f"Preliminary visual difference: {percentage:.2f}%"
)

print("Saved: static/detection_results.json")
print("Saved Before and After candidate crops.")
print("Candidate folder:", candidate_folder)

print(
    "\nThese are preliminary visual changes, "
    "not verified quarry expansion."
)
