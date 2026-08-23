import cv2
import numpy as np
import glob
import os
import matplotlib.pyplot as plt
import sys

# ==========================================
# 1. CONFIGURATION
# ==========================================
# PATH TO YOUR IMAGES
DATASET_PATH = r"C:\Users\satwika\OneDrive\Desktop\sem 6\Crowd_project\dataset\UCSDped2\Test\Test001"
EXTENSION = "*.tif"

# CALIBRATION CONSTANTS (Handcrafted Rules)
EDGE_SCALE = 100.0     # Increased by ~3.3x
FLOW_SCALE = 50.0     # How much "crowd" does 1 moving pixel represent?
EDGE_WEIGHT = 0.7      # 70% of count comes from edges (bodies)
FLOW_WEIGHT = 0.3      # 30% of count comes from motion

# ==========================================
# 2. EFDM ALGORITHM (The 20-Lines Logic)
# ==========================================
def efdm_process(prev_gray, curr_gray):
    h, w = curr_gray.shape

    # --- A. Edge Density (Local Crowds) ---
    # Detect edges (people shapes)
    edges = cv2.Canny(curr_gray, 50, 150)
    # Calculate density (0.0 to 1.0)
    edge_mean = np.mean(edges) / 255.0
    
    # --- B. Motion Flow (Temporal Crowds) ---
    # Farneback Optical Flow (Standard Dense Flow)
    flow = cv2.calcOpticalFlowFarneback(prev_gray, curr_gray, None, 
                                        0.5, 3, 15, 3, 5, 1.2, 0)
    # Magnitude = Speed of motion
    flow_mag = np.sqrt(flow[..., 0]**2 + flow[..., 1]**2)
    # Normalize flow (simple mean of movement)
    flow_mean = np.mean(flow_mag)

    # --- C. Perspective Correction (UCSD Walkway) ---
    # Create a vertical gradient (0.5 at top, 2.0 at bottom)
    # This simulates that people at the bottom are "bigger" (worth more pixels)
    # Note: In this scalar version, we apply it as a global multiplier for simplicity
    perspective_factor = 1.25 # Mean of linspace(0.5, 2.0)
    
    # --- D. Final Density Formula ---
    # Combine signals
    raw_density = (edge_mean * EDGE_SCALE * EDGE_WEIGHT) + \
                  (flow_mean * FLOW_SCALE * FLOW_WEIGHT)
    
    final_count = raw_density * perspective_factor
    
    # --- VISUALIZATION MAP (For "Density Mapping" Output) ---
    # We construct a visual map to show WHAT the algorithm sees
    edge_vis = (edges / 255.0) * EDGE_SCALE
    flow_vis = flow_mag * FLOW_SCALE
    # Blend them for display
    density_map = (edge_vis * 0.7) + (flow_vis * 0.3)
    
    return final_count, density_map

# ==========================================
# 3. MAIN LOOP
# ==========================================
search_path = os.path.join(DATASET_PATH, EXTENSION)
image_files = sorted(glob.glob(search_path))

if not image_files:
    print(f"[!] Error: No images found in {DATASET_PATH}")
    sys.exit(1)

print(f"Loaded {len(image_files)} frames.")
print("Running EdgeFlow Density Mapping (EFDM)...")
print("Press 'q' to quit.")

counts = []
prev_frame = cv2.imread(image_files[0], 0)

for i in range(1, len(image_files)):
    curr_frame = cv2.imread(image_files[i], 0)
    if curr_frame is None: break

    # Run EFDM
    count, map_vis = efdm_process(prev_frame, curr_frame)
    counts.append(count)
    
    # Update previous frame
    prev_frame = curr_frame

    # --- VISUALIZATION ---
    # 1. Normalize Density Map for Display (Jet Colormap)
    map_norm = cv2.normalize(map_vis, None, 0, 255, cv2.NORM_MINMAX)
    map_color = cv2.applyColorMap(map_norm.astype(np.uint8), cv2.COLORMAP_JET)
    
    # 2. Add Text
    cv2.putText(curr_frame, f"EFDM Count: {count:.2f}", (10, 30), 
                cv2.FONT_HERSHEY_SIMPLEX, 0.8, (0, 0, 255), 2)
    
    # 3. Stack Images (Input | Density Map)
    # Convert input to color for stacking
    curr_color = cv2.cvtColor(curr_frame, cv2.COLOR_GRAY2BGR)
    combined = np.hstack((curr_color, map_color))
    
    cv2.imshow("EFDM: Input vs Density Map", combined)
    
    if cv2.waitKey(30) & 0xFF == ord('q'):
        break

cv2.destroyAllWindows()

# ==========================================
# 4. PLOT RESULTS
# ==========================================
plt.figure(figsize=(10, 5))
plt.plot(counts, label='EFDM Estimated Count', color='blue', linewidth=2)
plt.title("Crowd Counting over Time (Unsupervised EFDM)")
plt.xlabel("Frame Index")
plt.ylabel("Number of People")
plt.grid(True, alpha=0.3)
plt.legend()
plt.show()