import os
import io
import time
import gc  # Added for memory management
import subprocess
from datetime import datetime
from PIL import Image, ImageFile
from pyspark.sql import SparkSession
from pyspark import SparkFiles
from pyspark.sql.functions import reverse, split, col, lit
import numpy as np
import torch
from crowd_count import CrowdCounter
from pyspark import SparkFiles
import gc
    
# Essential for handling large or slightly broken images
ImageFile.LOAD_TRUNCATED_IMAGES = True

# ---------------------------------------------------------
# 1. INITIALIZE SPARK (Optimized for Local/Docker)
# ---------------------------------------------------------
spark = SparkSession.builder \
    .appName("CrowdPulse_Gold_Processor") \
    .master("local[*]") \
    .config("spark.driver.memory", "6g") \
    .config("spark.executor.memory", "4g") \
    .config("spark.python.worker.memory", "2g") \
    .config("spark.network.timeout", "1000s") \
    .config("spark.executor.heartbeatInterval", "100s") \
    .config("spark.sql.session.timeZone", "UTC") \
    .enableHiveSupport() \
    .getOrCreate()

# ---------------------------------------------------------
# 2. DISTRIBUTE FILES TO WORKERS
# ---------------------------------------------------------
base_path = "/home/jovyan/work/"
spark.sparkContext.addPyFile(os.path.join(base_path, "model.py"))
spark.sparkContext.addPyFile(os.path.join(base_path, "crowd_count.py"))
spark.sparkContext.addFile(os.path.join(base_path, "CSRNet.pth"))

print("Infrastructure: Model and Weights distributed to workers.")

# ---------------------------------------------------------
# 3. DEFINE GPU-AWARE WORKER LOGIC
# ---------------------------------------------------------
def process_partition(iterator):

    
    device = "cuda" if torch.cuda.is_available() else "cpu"
    resolved_weights_path = SparkFiles.get("CSRNet.pth")
    
    try:
        counter = CrowdCounter(resolved_weights_path, device=device)
    except Exception as e:
        print(f"Failed to initialize model on {device}: {e}")
        return iter([])

    results = []
    for row in iterator:
        try:
            count = counter.predict(row.image_bytes)
            results.append((
                row.filename, 
                float(count), 
                datetime.now()
            ))
            print(f">>> [AI {device}] Processed: {row.filename} | Count: {count}")
        except Exception as e:
            print(f"Error processing {row.filename}: {e}")
            results.append((row.filename, -1.0, datetime.now()))
    
    # Clean up worker memory after partition is done
    del counter
    if torch.cuda.is_available():
        torch.cuda.empty_cache()
    gc.collect()
            
    return iter(results)

# ---------------------------------------------------------
# 4. DATA PREPARATION
# ---------------------------------------------------------
print("Preparing DataFrames...")

silver_df = spark.read.parquet("hdfs://namenode:9000/user/crowd_project/silver_index")
raw_images_df = spark.read.format("binaryFile").load("hdfs://namenode:9000/user/crowd_project/raw_data/")

bronze_df = raw_images_df.withColumn("filename", reverse(split(col("path"), "/"))[0]) \
    .withColumnRenamed("content", "image_bytes") \
    .select("filename", "image_bytes")

full_input_df = silver_df.join(bronze_df, "filename").select(silver_df["filename"], "image_bytes")

# ---------------------------------------------------------
# 5. BATCHED EXECUTION (Memory & Stability Optimized)
# ---------------------------------------------------------
output_path = "hdfs://namenode:9000/user/crowd_project/gold_pred"

print("Starting Batch Processing...")
all_filenames_rows = full_input_df.select("filename").collect()
all_filenames = [row.filename for row in all_filenames_rows]

# REDUCED BATCH SIZE: 10 is much safer for Docker memory limits
batch_size = 10 
total_images = len(all_filenames)

for i in range(0, total_images, batch_size):
    current_batch_list = all_filenames[i:i+batch_size]
    batch_df = full_input_df.filter(col("filename").isin(current_batch_list))
    
    batch_num = (i // batch_size) + 1
    total_batches = int(np.ceil(total_images/batch_size))
    print(f"\n--- BATCH {batch_num}/{total_batches} (Images {i} to {min(i+batch_size, total_images)}) ---")
    
    # Execution
    batch_rdd = batch_df.rdd.mapPartitions(process_partition)
    
    try:
        batch_results_df = batch_rdd.toDF(["filename", "predicted_count", "ingest_timestamp"])
        batch_results_df.write.mode("append").parquet(output_path)
        
        # STABILITY FIXES
        print(f"--- BATCH {batch_num} SUCCESS. Flushing memory... ---")
        batch_results_df.unpersist()
    except Exception as e:
        print(f"Batch {batch_num} failed: {e}")
    
    # Force Garbage Collection & Sleep for HDFS lease release
    gc.collect()
    time.sleep(5) 

# ---------------------------------------------------------
# 6. HIVE TABLE REGISTRATION
# ---------------------------------------------------------
print("Synchronizing Hive Metastore...")
spark.sql("DROP TABLE IF EXISTS crowd_final_analysis")
spark.sql(f"""
    CREATE EXTERNAL TABLE crowd_final_analysis (
        filename STRING,
        predicted_count FLOAT,
        ingest_timestamp TIMESTAMP
    )
    STORED AS PARQUET
    LOCATION '{output_path}'
""")
spark.catalog.refreshTable("crowd_final_analysis")

print("SUCCESS: Gold Layer is live.")
