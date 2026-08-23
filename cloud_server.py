import os
import cv2
import numpy as np
import time
from collections import deque
from kafka import KafkaConsumer
from statsmodels.tsa.arima.model import ARIMA

# --- CONFIGURATION ---
KAFKA_TOPIC = os.getenv('KAFKA_FRAME_TOPIC', 'crowd-frames')
KAFKA_SERVER = os.getenv('KAFKA_BOOTSTRAP_SERVERS', 'localhost:9092')

# --- BRAIN (Logic) ---
class CrowdRiskBrain:
    def __init__(self, buffer_size=30):
        self.history = deque(maxlen=buffer_size)

    def analyze(self, current_count):
        self.history.append(current_count)
        if len(self.history) < 15:
            return current_count, "CALIBRATING...", (128, 128, 128)

        data_list = list(self.history)
        try:
            model = ARIMA(data_list, order=(1, 1, 0))
            model_fit = model.fit()
            forecast = model_fit.forecast(steps=5)
            prediction = max(0, float(forecast[-1]))
        except:
            prediction = current_count

        mean = np.mean(data_list)
        std = np.std(data_list)
        if std == 0: std = 0.001
        threshold = mean + (3 * std)

        if current_count > threshold and current_count > 5:
            return round(prediction, 1), "CRITICAL", (0, 0, 255)
        elif prediction > threshold:
            return round(prediction, 1), "WARNING", (0, 255, 255)
        else:
            return round(prediction, 1), "SAFE", (0, 255, 0)

# --- INITIALIZATION ---
# ... inside cloud_server.py ...

print("--- CONNECTING TO CLOUD SERVER ---")
consumer = KafkaConsumer(
    KAFKA_TOPIC,
    bootstrap_servers=[KAFKA_SERVER],
    auto_offset_reset='earliest', # Read from start
    group_id=None,                # <--- NEW: Be anonymous (Forget history)
    enable_auto_commit=False      # <--- NEW: Don't mark as "read"
)

# ... rest of the code ...

brain = CrowdRiskBrain()
subtractor = cv2.createBackgroundSubtractorKNN(history=500, dist2Threshold=400, detectShadows=True)

print("Waiting for video stream...")

for msg in consumer:
    # 1. DECODE IMAGE
    # Convert bytes back to numpy array
    nparr = np.frombuffer(msg.value, np.uint8)
    frame = cv2.imdecode(nparr, cv2.IMREAD_COLOR)
    
    if frame is None: continue

    # Resize back up for viewing (Optional)
    display_frame = cv2.resize(frame, (640, 480))
    
    # 2. RUN PROCESSING (CV)
    fgmask = subtractor.apply(frame) # Use the small frame for calc (faster)
    _, fgmask = cv2.threshold(fgmask, 250, 255, cv2.THRESH_BINARY)
    kernel = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (3, 3))
    opening = cv2.morphologyEx(fgmask, cv2.MORPH_OPEN, kernel)
    
    dist = cv2.distanceTransform(opening, cv2.DIST_L2, 5)
    if dist.max() > 0:
        ret, heads = cv2.threshold(dist, 0.4 * dist.max(), 255, 0)
    else:
        heads = np.zeros_like(dist)
    
    heads = np.uint8(heads)
    count_val, _ = cv2.connectedComponents(heads)
    actual_count = max(0, count_val - 1)
    
    # 3. RUN ANALYTICS (TSA)
    pred, status, color = brain.analyze(actual_count)
    
    # 4. VISUALIZE
    cv2.putText(display_frame, f"CLOUD PROCESSED", (10, 30), cv2.FONT_HERSHEY_SIMPLEX, 0.7, (0, 255, 0), 2)
    cv2.putText(display_frame, f"Count: {actual_count} | Pred: {pred}", (10, 60), cv2.FONT_HERSHEY_SIMPLEX, 0.7, (255, 255, 255), 2)
    cv2.putText(display_frame, f"STATUS: {status}", (10, 90), cv2.FONT_HERSHEY_SIMPLEX, 0.7, color, 2)
    
    cv2.imshow('Cloud Dashboard (Receiving from Kafka)', display_frame)
    
    if cv2.waitKey(1) & 0xFF == 27: break

cv2.destroyAllWindows()
