import cv2
import numpy as np
import glob
import os
import sys

# --- CONFIGURATION ---
DATASET_PATH = r"C:\Users\satwika\OneDrive\Desktop\sem 6\Crowd_project\dataset\UCSDped2\Test\Test001"
EXTENSION = "*.tif"

# --- TUNING PARAMETERS (The "Magic Numbers") ---
# Size of a person (in pixels) at the very TOP of the walkway (Far away)
AREA_TOP = 80.0   
# Size of a person (in pixels) at the very BOTTOM of the walkway (Close up)
AREA_BOTTOM = 300.0 

# --- 1. SETUP ---
fgbg = cv2.createBackgroundSubtractorMOG2(history=500, varThreshold=16, detectShadows=True)

# Load Images
search_path = os.path.join(DATASET_PATH, EXTENSION)
image_files = sorted(glob.glob(search_path))

if not image_files:
    print(f"[!] No images found in {DATASET_PATH}")
    sys.exit(1)

print("Starting Geometric Counting... Press 'q' to quit.")

# --- 2. DEFINE ROI (The "Mask" to ignore grass) ---
# We create a polygon that covers ONLY the walkway for UCSDped2
# You might need to tweak these numbers slightly if your camera angle is different
roi_points = np.array([
    [30, 0],      # Top Left
    [360, 0],     # Top Right
    [360, 240],   # Bottom Right
    [0, 240]      # Bottom Left (adjust to cut out grass)
], dtype=np.int32)

for img_path in image_files:
    frame = cv2.imread(img_path)
    if frame is None: continue
    
    height, width = frame.shape[:2]
    
    # --- A. APPLY ROI ---
    # Create a black mask
    mask_roi = np.zeros((height, width), dtype=np.uint8)
    # Fill the walkway with white
    cv2.fillPoly(mask_roi, [roi_points], 255)
    
    # Apply background subtraction
    fgmask = fgbg.apply(frame)
    
    # Cut out the grass (keep only what's inside ROI)
    fgmask = cv2.bitwise_and(fgmask, fgmask, mask=mask_roi)

    # --- B. CLEAN NOISE ---
    # Remove shadows (gray pixels)
    _, fgmask = cv2.threshold(fgmask, 200, 255, cv2.THRESH_BINARY)
    # Morphological Open (remove tiny white dots)
    kernel = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (3, 3))
    fgmask = cv2.morphologyEx(fgmask, cv2.MORPH_OPEN, kernel)

    # --- C. GEOMETRIC COUNTING (The Math) ---
    # We create a "Weight Map" where every pixel's value depends on its Y position
    # Weight = 1.0 / Expected_Person_Area_At_This_Y
    
    count = 0.0
    
    # Get all white pixel coordinates (y, x)
    # This is much faster than looping with for-loops
    ys, xs = np.where(fgmask == 255)
    
    if len(ys) > 0:
        # Calculate expected area for each pixel's Y coordinate using linear interpolation
        # Formula: Area = (Slope * y) + Intercept
        # We linearly interpolate between AREA_TOP (at y=0) and AREA_BOTTOM (at y=height)
        slope = (AREA_BOTTOM - AREA_TOP) / height
        expected_areas = (slope * ys) + AREA_TOP
        
        # Add 1/Area for each pixel
        weights = 1.0 / expected_areas
        count = np.sum(weights)

    # --- VISUALIZATION ---
    # Draw ROI on frame
    cv2.polylines(frame, [roi_points], True, (255, 0, 0), 2)
    
    # Show Mask (What the computer sees)
    cv2.imshow("Cleaned Mask (ROI)", fgmask)
    
    # Show Result
    cv2.putText(frame, f"Count: {count:.2f}", (10, 60), 
                cv2.FONT_HERSHEY_SIMPLEX, 1, (0, 0, 255), 2)
    
    cv2.imshow('Geometric Crowd Counting', frame)

    if cv2.waitKey(30) & 0xFF == ord('q'):
        break

cv2.destroyAllWindows()