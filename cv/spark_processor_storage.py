import cv2
import numpy as np
import pyspark.sql.functions as F
from pyspark.sql import SparkSession
from pyspark.sql.types import StringType, StructType, StructField, IntegerType, FloatType
import os

# --- PATHS (The "Hadoop" Simulation) ---
# We use local folders to simulate HDFS storage
HDFS_RAW_PATH = "C:/crowd_project/hdfs_mock/raw_video_lake"
HDFS_PROCESSED_PATH = "C:/crowd_project/hdfs_mock/hive_warehouse"
CHECKPOINT_RAW = "C:/crowd_project/checkpoints/raw"
CHECKPOINT_PROC = "C:/crowd_project/checkpoints/proc"

# Ensure directories exist
os.makedirs(HDFS_RAW_PATH, exist_ok=True)
os.makedirs(HDFS_PROCESSED_PATH, exist_ok=True)
os.makedirs(CHECKPOINT_RAW, exist_ok=True)
os.makedirs(CHECKPOINT_PROC, exist_ok=True)

# --- CV LOGIC (Global State for Background Subtraction) ---
class GlobalCV:
    subtractor = None

def process_frame_logic(image_bytes):
    if not image_bytes: return (0, "NO_DATA", 0.0)
    
    # 1. Decode
    nparr = np.frombuffer(image_bytes, np.uint8)
    frame = cv2.imdecode(nparr, cv2.IMREAD_COLOR)
    if frame is None: return (0, "ERROR", 0.0)

    # 2. Init Subtractor
    if GlobalCV.subtractor is None:
        GlobalCV.subtractor = cv2.createBackgroundSubtractorKNN(history=500, dist2Threshold=400, detectShadows=True)
    
    # 3. Process
    fgmask = GlobalCV.subtractor.apply(frame)
    _, fgmask = cv2.threshold(fgmask, 250, 255, cv2.THRESH_BINARY)
    kernel = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (3, 3))
    opening = cv2.morphologyEx(fgmask, cv2.MORPH_OPEN, kernel)
    
    dist = cv2.distanceTransform(opening, cv2.DIST_L2, 5)
    heads = np.zeros_like(dist)
    if dist.max() > 0:
        _, heads = cv2.threshold(dist, 0.4 * dist.max(), 255, 0)
    
    heads = np.uint8(heads)
    count_val, _ = cv2.connectedComponents(heads)
    actual_count = max(0, count_val - 1)
    
    # 4. Status
    status = "SAFE"
    if actual_count > 10: status = "WARNING"
    if actual_count > 20: status = "CRITICAL"
    
    return (actual_count, status, float(actual_count))

# Define Schema
result_schema = StructType([
    StructField("head_count", IntegerType(), False),
    StructField("status", StringType(), False),
    StructField("prediction", FloatType(), False)
])

process_frame_udf = F.udf(process_frame_logic, result_schema)

# --- MAIN PIPELINE ---
spark = SparkSession.builder \
    .appName("CrowdStorageEngine") \
    .config("spark.jars.packages", "org.apache.spark:spark-sql-kafka-0-10_2.12:3.5.0") \
    .getOrCreate()

spark.sparkContext.setLogLevel("WARN")

# 1. READ STREAM
print("--- READING KAFKA STREAM ---")
raw_stream = spark.readStream \
    .format("kafka") \
    .option("kafka.bootstrap.servers", "localhost:9092") \
    .option("subscribe", os.getenv("KAFKA_FRAME_TOPIC", "crowd-frames")) \
    .option("startingOffsets", "latest") \
    .load()

# 2. PREPARE STREAMS
# Stream A: Raw Data (Timestamp + Binary Bytes)
raw_df = raw_stream.select(
    F.col("timestamp"),
    F.col("value").alias("binary_image_data")
)

# Stream B: Processed Analytics (Timestamp + Count + Status)
processed_df = raw_stream.select(
    F.col("timestamp"),
    process_frame_udf(F.col("value")).alias("analytics")
).select(
    F.col("timestamp"),
    F.col("analytics.head_count"),
    F.col("analytics.status"),
    F.col("analytics.prediction")
)

# 3. WRITE STREAMS (The Storage Action)

# Task A: Archive Raw Data to HDFS (Parquet Format)
# We use Parquet because it handles binary data efficiently
query_raw = raw_df.writeStream \
    .outputMode("append") \
    .format("parquet") \
    .option("path", HDFS_RAW_PATH) \
    .option("checkpointLocation", CHECKPOINT_RAW) \
    .start()

# Task B: Save Analytics to Hive/CSV
# We write to CSV so it's human-readable for the demo
query_proc = processed_df.writeStream \
    .outputMode("append") \
    .format("csv") \
    .option("path", HDFS_PROCESSED_PATH) \
    .option("checkpointLocation", CHECKPOINT_PROC) \
    .start()

# Task C: Show on Console (So you know it's working)
query_console = processed_df.writeStream \
    .outputMode("append") \
    .format("console") \
    .option("truncate", "false") \
    .start()

print("--- SYSTEM RUNNING: WRITING TO HDFS & HIVE ---")
spark.streams.awaitAnyTermination()
