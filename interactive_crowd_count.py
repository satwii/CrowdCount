import cv2
import numpy as np
import glob
import os
import sys

# ==========================================
# CONFIGURATION
# ==========================================
# Update this path to your actual image folder
DATASET_PATH = r"C:\Users\satwika\OneDrive\Desktop\sem 6\Crowd_project\dataset\UCSDped2\Test\Test001"
EXTENSION = "*.tif"

# ==========================================
# INITIALIZATION
# ==========================================
# Background Subtractor (MOG2 is standard for fixed cameras)
fgbg = cv2.createBackgroundSubtractorMOG2(history=500, varThreshold=16, detectShadows=True)

# Load Images
search_path = os.path.join(DATASET_PATH, EXTENSION)
image_files = sorted(glob.glob(search_path))

if not image_files:
    print(f"[!] Error: No images found in {DATASET_PATH}")
    sys.exit(1)

# Global variables for trackbars
threshold_val = 200      # Filters out gray shadows
min_area_val = 50        # Filters out small noise (leaves, bugs)
person_size_val = 150    # How many pixels = 1 person?

def on_trackbar(val):
    pass # Dummy function required for trackbars

# Create Window & Sliders
cv2.namedWindow("Control Panel")
cv2.createTrackbar("Shadow Thresh", "Control Panel", 200, 255, on_trackbar)
cv2.createTrackbar("Noise Filter (Min Area)", "Control Panel", 50, 500, on_trackbar)
cv2.createTrackbar("Person Size (Pixels)", "Control Panel", 150, 800, on_trackbar)

print("--- CONTROLS ---")
print("SPACE: Pause/Play")
print("   Q : Quit")
print("----------------")

# ROI: Define the walkway polygon (approximate for UCSD)
# This ignores the grass at the bottom-left and building at top-right
roi_points = np.array([
    [0, 0], [360, 0], [360, 240], [0, 240] 
], dtype=np.int32)
# Note: You can edit these points if you want a tighter crop

idx = 0
paused = False

while True:
    # 1. Image Loading Loop
    if not paused:
        if idx >= len(image_files):
            idx = 0 # Loop back to start
        img_path = image_files[idx]
        idx += 1
    else:
        img_path = image_files[idx - 1] # Stay on current frame

    frame = cv2.imread(img_path)
    if frame is None: break
    
    # 2. Update Parameters from Sliders
    threshold_val = cv2.getTrackbarPos("Shadow Thresh", "Control Panel")
    min_area_val = cv2.getTrackbarPos("Noise Filter (Min Area)", "Control Panel")
    person_size_val = cv2.getTrackbarPos("Person Size (Pixels)", "Control Panel")
    if person_size_val < 1: person_size_val = 1 # Safety

    # 3. Apply Background Subtraction
    fgmask = fgbg.apply(frame)

    # 4. Remove Shadows (Thresholding)
    # Shadows are usually gray (value ~127). We want only WHITE (255) objects.
    _, fgmask = cv2.threshold(fgmask, threshold_val, 255, cv2.THRESH_BINARY)

    # 5. Clean Noise (Morphology)
    # This fills small holes inside people and removes white dots outside
    kernel = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (3, 3))
    fgmask = cv2.morphologyEx(fgmask, cv2.MORPH_OPEN, kernel)
    fgmask = cv2.morphologyEx(fgmask, cv2.MORPH_CLOSE, kernel)

    # 6. Blob Analysis (Contours)
    contours, _ = cv2.findContours(fgmask, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
    
    total_count = 0
    output_frame = frame.copy()

    for cnt in contours:
        area = cv2.contourArea(cnt)

        # Filter: Ignore small noise
        if area < min_area_val:
            continue

        x, y, w, h = cv2.boundingRect(cnt)
        
        # COUNTING LOGIC:
        # If area is small (1 person size) -> Count = 1
        # If area is big (3 person size) -> Count = Area / Person_Size
        # We add 0.5 to round to nearest integer
        blob_count = int((area / person_size_val) + 0.4)
        
        # Force at least 1 person if blob is significant
        if blob_count < 1: blob_count = 1
        
        total_count += blob_count

        # Visualization
        color = (0, 255, 0) # Green
        if blob_count > 1: color = (0, 0, 255) # Red for groups
            
        cv2.rectangle(output_frame, (x, y), (x+w, y+h), color, 2)
        cv2.putText(output_frame, str(blob_count), (x, y-5), 
                    cv2.FONT_HERSHEY_SIMPLEX, 0.5, color, 2)

    # 7. Display Stats
    cv2.putText(output_frame, f"Crowd Count: {total_count}", (10, 30), 
                cv2.FONT_HERSHEY_SIMPLEX, 1, (0, 255, 255), 2)
    
    # Stack images: Original with Boxes | Black & White Mask
    # We convert mask to color so they can be stacked
    mask_bgr = cv2.cvtColor(fgmask, cv2.COLOR_GRAY2BGR)
    combined = np.hstack((output_frame, mask_bgr))
    
    cv2.imshow("Control Panel", combined)

    # Keyboard Controls
    key = cv2.waitKey(30) & 0xFF
    if key == ord('q'):
        break
    elif key == ord(' '):
        paused = not paused

cv2.destroyAllWindows()