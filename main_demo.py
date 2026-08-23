import cv2
import numpy as np
import os
import time
import json
import warnings
from collections import deque
from statsmodels.tsa.arima.model import ARIMA
from kafka import KafkaProducer

warnings.filterwarnings("ignore")

# ==========================================
# CONFIGURATION
# ==========================================
DATASET_PATH = r'dataset/UCSDped2/Test/Test001' # Update if needed
KAFKA_TOPIC = os.getenv('KAFKA_METRICS_TOPIC', 'crowd-metrics')
KAFKA_SERVER = os.getenv('KAFKA_BOOTSTRAP_SERVERS', 'localhost:9092')
AREA_SQM = 50.0

# ==========================================
# KAFKA SETUP (The "Pipe" Connection)
# ==========================================
try:
    producer = KafkaProducer(
        bootstrap_servers=[KAFKA_SERVER],
        value_serializer=lambda x: json.dumps(x).encode('utf-8')
    )
    print("✅ Connected to Kafka Server!")
except Exception as e:
    print(f"❌ Kafka Error: {e}")
    print("Running in OFFLINE mode (Demo only)")
    producer = None

# ==========================================
# BRAIN & SENSOR LOGIC (Same as before)
# ==========================================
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
            status = "CRITICAL"
            color = (0, 0, 255)
        elif prediction > threshold:
            status = "WARNING"
            color = (0, 255, 255)
        else:
            status = "SAFE"
            color = (0, 255, 0)

        return round(prediction, 1), status, color

def get_frames(folder):
    files = sorted([f for f in os.listdir(folder) if f.endswith('.tif')])
    for f in files:
        yield cv2.imread(os.path.join(folder, f))

# Initialize
brain = CrowdRiskBrain()
subtractor = cv2.createBackgroundSubtractorKNN(history=500, dist2Threshold=400, detectShadows=True)

print(f"--- STARTING SMART CITY SENSOR ---")

for frame in get_frames(DATASET_PATH):
    if frame is None: break
    
    # CV PIPELINE
    fgmask = subtractor.apply(frame)
    _, fgmask = cv2.threshold(fgmask, 250, 255, cv2.THRESH_BINARY)
    kernel = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (5, 5))
    opening = cv2.morphologyEx(fgmask, cv2.MORPH_OPEN, kernel)
    opening = cv2.morphologyEx(opening, cv2.MORPH_CLOSE, kernel)
    dist = cv2.distanceTransform(opening, cv2.DIST_L2, 5)
    
    if dist.max() > 0:
        ret, heads = cv2.threshold(dist, 0.4 * dist.max(), 255, 0)
    else:
        heads = np.zeros_like(dist)
    
    heads = np.uint8(heads)
    count_val, _ = cv2.connectedComponents(heads)
    actual_count = max(0, count_val - 1)
    
    # BRAIN ANALYSIS
    pred, status, status_color = brain.analyze(actual_count)
    
    # --- SEND TO KAFKA (The Big Data Part) ---
   # --- SEND TO KAFKA (The Big Data Part) ---
    if producer:
        data_packet = {
            'timestamp': time.time(),
            'camera_id': 'CAM_01_GATE_A',
            'head_count': actual_count,
            'prediction': pred,
            'risk_status': status
        }
        producer.send(KAFKA_TOPIC, value=data_packet)
        producer.flush()  # <--- ADD THIS LINE (Forces the send immediately)
        print(f"Sent to Kafka: {data_packet['risk_status']} | Count: {actual_count}")

    # VISUALIZATION
    cv2.putText(frame, f"Count: {actual_count} | Pred: {pred}", (10, 30), cv2.FONT_HERSHEY_SIMPLEX, 0.7, (255, 255, 255), 2)
    cv2.putText(frame, f"STATUS: {status}", (10, 60), cv2.FONT_HERSHEY_SIMPLEX, 0.7, status_color, 2)
    cv2.imshow('Smart City Dashboard', frame)

    if cv2.waitKey(30) & 0xFF == 27: break

cv2.destroyAllWindows()
if producer: producer.close()
