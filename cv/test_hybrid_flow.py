import cv2
import numpy as np
import glob
import os
import sys

# --- CONFIGURATION ---
DATASET_PATH = r"C:\Users\satwika\OneDrive\Desktop\sem 6\Crowd_project\dataset\UCSDped2\Test\Test001"
EXTENSION = "*.tif"

# --- 1. SETUP ---
# Background Subtractor (Cleans the noise)
fgbg = cv2.createBackgroundSubtractorMOG2(history=500, varThreshold=25, detectShadows=True)

# Feature Params (What to track)
feature_params = dict(maxCorners=200, qualityLevel=0.05, minDistance=7, blockSize=7)

# Optical Flow Params (How to track)
lk_params = dict(winSize=(15, 15), maxLevel=2,
                 criteria=(cv2.TERM_CRITERIA_EPS | cv2.TERM_CRITERIA_COUNT, 10, 0.03))

# Load Images
search_path = os.path.join(DATASET_PATH, EXTENSION)
image_files = sorted(glob.glob(search_path))

if not image_files:
    print(f"[!] No images found in {DATASET_PATH}")
    sys.exit(1)

# Initialize
old_frame = cv2.imread(image_files[0])
old_gray = cv2.cvtColor(old_frame, cv2.COLOR_BGR2GRAY)
p0 = None # Initial points
mask_lines = np.zeros_like(old_frame) # For drawing tracks

print("Running Hybrid Flow... Press 'q' to quit.")

for i in range(1, len(image_files)):
    frame = cv2.imread(image_files[i])
    if frame is None: break
    frame_gray = cv2.cvtColor(frame, cv2.COLOR_BGR2GRAY)

    # --- STEP A: GET MOVING MASK ---
    # We use MOG2 to find ONLY the moving parts (people)
    fgmask = fgbg.apply(frame)
    # Clean up small noise (morphology)
    kernel = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (3, 3))
    fgmask = cv2.morphologyEx(fgmask, cv2.MORPH_OPEN, kernel)
    # Threshold to remove shadows (keep only bright white)
    _, valid_mask = cv2.threshold(fgmask, 200, 255, cv2.THRESH_BINARY)

    # --- STEP B: DETECT FEATURES INSIDE THE MASK ---
    # Every 5 frames, we look for new points to track, BUT...
    # We pass 'mask=valid_mask'. This tells OpenCV:
    # "Only look for points inside the moving white blobs. Ignore the grass."
    if p0 is None or len(p0) < 50 or i % 5 == 0:
        new_pts = cv2.goodFeaturesToTrack(old_gray, mask=valid_mask, **feature_params)
        if new_pts is not None:
            if p0 is None:
                p0 = new_pts
            else:
                p0 = np.concatenate((p0, new_pts), axis=0)

    # --- STEP C: OPTICAL FLOW TRACKING ---
    if p0 is not None and len(p0) > 0:
        # Calculate Flow
        p1, st, err = cv2.calcOpticalFlowPyrLK(old_gray, frame_gray, p0, None, **lk_params)
        
        # Select good points
        if p1 is not None:
            good_new = p1[st == 1]
            good_old = p0[st == 1]
            
            # Draw tracks
            for j, (new, old) in enumerate(zip(good_new, good_old)):
                a, b = new.ravel()
                c, d = old.ravel()
                # Only draw if the point moved at least 1 pixel (removes shaking leaves)
                dist = np.linalg.norm(new - old)
                if dist > 1.0: 
                    mask_lines = cv2.line(mask_lines, (int(a), int(b)), (int(c), int(d)), (0, 255, 0), 2)
                    frame = cv2.circle(frame, (int(a), int(b)), 3, (0, 0, 255), -1)
            
            p0 = good_new.reshape(-1, 1, 2)
        else:
            p0 = None

    # Overlay lines
    img = cv2.add(frame, mask_lines)
    
    # Fade out tracks so screen doesn't get too messy
    mask_lines = cv2.addWeighted(mask_lines, 0.9, mask_lines, 0, 0)

    # --- COUNTING ---
    # Simple logic: Area of motion / average person size
    count_est = np.sum(valid_mask > 0) / 200.0 # Tunable parameter

    cv2.putText(img, f"Active Tracks: {len(p0) if p0 is not None else 0}", (10, 30), 
                cv2.FONT_HERSHEY_SIMPLEX, 0.6, (255, 255, 0), 2)
    cv2.putText(img, f"Est. Count: {int(count_est)}", (10, 60), 
                cv2.FONT_HERSHEY_SIMPLEX, 0.8, (0, 255, 255), 2)
    
    cv2.imshow('Hybrid Crowd Flow', img)
    
    # Update Previous Frame
    old_gray = frame_gray.copy()

    if cv2.waitKey(30) & 0xFF == ord('q'):
        break

cv2.destroyAllWindows()