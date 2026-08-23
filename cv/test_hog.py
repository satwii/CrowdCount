import cv2
import glob
import os
import sys

# --- CONFIGURATION ---
# The path you provided earlier
DATASET_PATH = r"C:\Users\satwika\OneDrive\Desktop\sem 6\Crowd_project\dataset\UCSDped2\Test\Test001"
EXTENSION = "*.tif"  # UCSD dataset usually uses .tif or .jpg

# --- 1. INITIALIZE HOG DETECTOR ---
print("Initializing HOG Descriptor...")
hog = cv2.HOGDescriptor()
hog.setSVMDetector(cv2.HOGDescriptor_getDefaultPeopleDetector())

# --- 2. LOAD IMAGES ---
# Create the full search path (e.g., .../Test001/*.tif)
search_path = os.path.join(DATASET_PATH, EXTENSION)
image_files = sorted(glob.glob(search_path))

if not image_files:
    print(f"[!] Error: No images found in {DATASET_PATH}")
    print(f"    Checked for extension: {EXTENSION}")
    sys.exit(1)

print(f"Found {len(image_files)} images. Starting detection...")
print("Press 'q' to quit, any other key for next image.")

# --- 3. PROCESS LOOP ---
for img_path in image_files:
    # Load Image
    frame = cv2.imread(img_path)
    if frame is None:
        print(f"Could not load {img_path}")
        continue

    # Resize isn't strictly necessary for UCSD (images are small), 
    # but sometimes helps HOG accuracy if images are very small.
    # frame = cv2.resize(frame, (640, 480)) 

    # --- DETECT PEOPLE ---
    # winStride: Step size. (4,4) is slow but accurate. (8,8) is fast.
    # padding: Adds a buffer around image to detect people at edges.
    # scale: 1.05 means image shrinks by 5% at each layer.
    boxes, weights = hog.detectMultiScale(frame, winStride=(4, 4), padding=(8, 8), scale=1.05)
    
    person_count = len(boxes)

    # --- DRAW RESULTS ---
    for (x, y, w, h) in boxes:
        # Green Box
        cv2.rectangle(frame, (x, y), (x+w, y+h), (0, 255, 0), 2)
    
    # Add Filename and Count to visual
    filename = os.path.basename(img_path)
    cv2.putText(frame, f"File: {filename}", (10, 20), 
                cv2.FONT_HERSHEY_SIMPLEX, 0.5, (255, 255, 255), 1)
    cv2.putText(frame, f"Count: {person_count}", (10, 40), 
                cv2.FONT_HERSHEY_SIMPLEX, 0.5, (0, 0, 255), 2)

    # --- SHOW OUTPUT ---
    cv2.imshow("UCSD Dataset Test - HOG+SVM", frame)
    
    # Wait for key press
    key = cv2.waitKey(0) & 0xFF  # waitKey(0) waits indefinitely until you press a key
    if key == ord('q'):
        break

cv2.destroyAllWindows()
print("Test Finished.")