import cv2
import numpy as np
import glob
import os
import sys

# --- CONFIGURATION ---
# Path to your test images
DATASET_PATH = r"C:\Users\satwika\OneDrive\Desktop\sem 6\Crowd_project\dataset\UCSDped2\Test\Test001"
EXTENSION = "*.tif"

# --- CALIBRATION (The "Regression" Part) ---
# "How many white pixels equal 1 person?"
# You can tune this number. For UCSD, ~150-300 pixels is usually one person.
PIXELS_PER_PERSON = 250.0 

# --- 1. INITIALIZE BACKGROUND SUBTRACTOR ---
# We use MOG2 to detect "Active Pixel Area"
fgbg = cv2.createBackgroundSubtractorMOG2(history=500, varThreshold=25, detectShadows=True)

# --- 2. LOAD IMAGES ---
search_path = os.path.join(DATASET_PATH, EXTENSION)
image_files = sorted(glob.glob(search_path))

if not image_files:
    print(f"[!] No images found in {DATASET_PATH}")
    sys.exit(1)

print(f"Starting Regression on {len(image_files)} frames...")
print("Press 'q' to quit.")

# --- 3. RUN PIPELINE ---
for img_path in image_files:
    frame = cv2.imread(img_path)
    if frame is None: continue

    # A. Get Motion Mask
    fgmask = fgbg.apply(frame)

    # B. Clean Noise (Morphological Opening)
    # This removes tiny white dots so we only count real objects
    kernel = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (3, 3))
    fgmask = cv2.morphologyEx(fgmask, cv2.MORPH_OPEN, kernel)
    
    # Remove shadows (which are gray, usually value 127) by thresholding
    _, fgmask = cv2.threshold(fgmask, 200, 255, cv2.THRESH_BINARY)

    # C. Calculate "Motion Energy" (Total White Pixels)
    total_motion_pixels = np.sum(fgmask == 255)
    
    # D. Regression Formula: Area -> Count
    # We add a small "0.5" to round to the nearest whole number
    estimated_count = total_motion_pixels / PIXELS_PER_PERSON
    
    # --- VISUALIZATION ---
    # 1. Show the Mask (What the computer counts)
    cv2.imshow("Motion Energy (White Pixels)", fgmask)
    
    # 2. Show the Result on Original Frame
    cv2.putText(frame, f"Motion Pixels: {total_motion_pixels}", (10, 30), 
                cv2.FONT_HERSHEY_SIMPLEX, 0.6, (255, 255, 0), 2)
    cv2.putText(frame, f"Est. Crowd Count: {estimated_count:.1f}", (10, 60), 
                cv2.FONT_HERSHEY_SIMPLEX, 0.8, (0, 0, 255), 2)
    
    cv2.imshow("Regression Result", frame)

    if cv2.waitKey(30) & 0xFF == ord('q'):
        break

cv2.destroyAllWindows()