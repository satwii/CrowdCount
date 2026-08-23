import cv2
import glob
import os
import sys

# --- CONFIGURATION ---
DATASET_PATH = r"C:\Users\satwika\OneDrive\Desktop\sem 6\Crowd_project\dataset\UCSDped2\Test\Test001"
EXTENSION = "*.tif"

# --- 1. INITIALIZE BACKGROUND SUBTRACTOR ---
# history=500: Learns background over 500 frames
# varThreshold=16: Threshold for detecting motion (lower = more sensitive)
# detectShadows=True: Removes gray shadows so you only see people
fgbg = cv2.createBackgroundSubtractorMOG2(history=500, varThreshold=25, detectShadows=True)

# --- 2. LOAD IMAGES ---
search_path = os.path.join(DATASET_PATH, EXTENSION)
image_files = sorted(glob.glob(search_path))

if not image_files:
    print(f"[!] Error: No images found in {DATASET_PATH}")
    sys.exit(1)

print(f"Found {len(image_files)} images. Press 'q' to quit.")

for img_path in image_files:
    frame = cv2.imread(img_path)
    if frame is None: continue

    # --- 3. APPLY BACKGROUND SUBTRACTION ---
    # This creates a binary mask: White = Moving Object, Black = Background
    fgmask = fgbg.apply(frame)

    # --- 4. CLEAN UP NOISE (Morphological Ops) ---
    # Removes small white dots (noise) and fills in holes in the people
    kernel = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (3, 3))
    fgmask = cv2.morphologyEx(fgmask, cv2.MORPH_OPEN, kernel)

    # --- 5. DETECT CONTOURS (Find the blobs) ---
    contours, _ = cv2.findContours(fgmask, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
    
    person_count = 0
    for cnt in contours:
        # Filter out tiny movements (leaves shaking, noise)
        area = cv2.contourArea(cnt)
        if area > 50:  # Minimum size to count as a person
            x, y, w, h = cv2.boundingRect(cnt)
            # Draw green box around moving object
            cv2.rectangle(frame, (x, y), (x+w, y+h), (0, 255, 0), 2)
            person_count += 1

    # --- 6. DISPLAY ---
    cv2.putText(frame, f"Moving People: {person_count}", (10, 30), 
                cv2.FONT_HERSHEY_SIMPLEX, 0.6, (0, 0, 255), 2)
    
    # Show the original frame with boxes AND the black/white mask
    cv2.imshow("UCSD Motion Detection", frame)
    cv2.imshow("Mask (White=Motion)", fgmask)

    # Fast waitKey so it plays like a video (30ms delay)
    if cv2.waitKey(30) & 0xFF == ord('q'):
        break

cv2.destroyAllWindows()