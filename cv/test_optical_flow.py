import cv2
import numpy as np
import glob
import os
import sys

# --- CONFIGURATION ---
DATASET_PATH = r"C:\Users\satwika\OneDrive\Desktop\sem 6\Crowd_project\dataset\UCSDped2\Test\Test001"
EXTENSION = "*.tif"

# --- PARAMETERS ---
# Shi-Tomasi Corner Detection Params (What to track)
feature_params = dict(maxCorners=200,    # Max points to track
                      qualityLevel=0.01, # Quality threshold
                      minDistance=7,     # Min distance between points
                      blockSize=7)

# Lucas-Kanade Optical Flow Params (How to track)
lk_params = dict(winSize=(15, 15),
                 maxLevel=2,
                 criteria=(cv2.TERM_CRITERIA_EPS | cv2.TERM_CRITERIA_COUNT, 10, 0.03))

# --- LOAD IMAGES ---
search_path = os.path.join(DATASET_PATH, EXTENSION)
image_files = sorted(glob.glob(search_path))

if not image_files:
    print(f"[!] No images found in {DATASET_PATH}")
    sys.exit(1)

# Take first frame
old_frame = cv2.imread(image_files[0])
old_gray = cv2.cvtColor(old_frame, cv2.COLOR_BGR2GRAY)

# Create a mask image for drawing purposes
mask = np.zeros_like(old_frame)

# Detect initial points to track
p0 = cv2.goodFeaturesToTrack(old_gray, mask=None, **feature_params)

print("Starting Optical Flow Tracking... Press 'q' to quit.")

for i in range(1, len(image_files)):
    frame = cv2.imread(image_files[i])
    if frame is None: break
    frame_gray = cv2.cvtColor(frame, cv2.COLOR_BGR2GRAY)

    # --- CALCULATE OPTICAL FLOW ---
    # p1: New positions of points
    # st: Status (1 = found, 0 = lost)
    # err: Error
    p1, st, err = cv2.calcOpticalFlowPyrLK(old_gray, frame_gray, p0, None, **lk_params)

    # Select good points
    if p1 is not None:
        good_new = p1[st == 1]
        good_old = p0[st == 1]

    # --- DRAW TRACKS ---
    for j, (new, old) in enumerate(zip(good_new, good_old)):
        a, b = new.ravel()
        c, d = old.ravel()
        # Draw line (track)
        mask = cv2.line(mask, (int(a), int(b)), (int(c), int(d)), (0, 255, 0), 2)
        # Draw current point
        frame = cv2.circle(frame, (int(a), int(b)), 3, (0, 0, 255), -1)

    img = cv2.add(frame, mask)

    # --- UPDATE VARIABLES ---
    # Update the previous frame and previous points
    old_gray = frame_gray.copy()
    p0 = good_new.reshape(-1, 1, 2)
    
    # RE-DETECT POINTS every 5 frames 
    # (To catch new people entering the screen)
    if i % 5 == 0:
        # Detect new points to add to the tracker
        new_features = cv2.goodFeaturesToTrack(frame_gray, mask=None, **feature_params)
        if new_features is not None:
            # Add new points to existing ones
            p0 = np.concatenate((p0, new_features), axis=0)
    
    # --- COUNTING LOGIC ---
    # In Optical Flow, count is roughly proportional to number of active points
    # divided by average points per person (e.g., 1 person = ~10 tracked points)
    estimated_people = len(p0) / 10.0

    cv2.putText(img, f"Tracked Points: {len(p0)}", (10, 30), 
                cv2.FONT_HERSHEY_SIMPLEX, 0.6, (255, 255, 0), 2)
    cv2.putText(img, f"Est. Count: {int(estimated_people)}", (10, 60), 
                cv2.FONT_HERSHEY_SIMPLEX, 0.8, (0, 255, 255), 2)

    cv2.imshow('Optical Flow Crowd Tracking', img)
    
    # Slow down slightly to see the flow
    if cv2.waitKey(30) & 0xFF == ord('q'):
        break

cv2.destroyAllWindows()