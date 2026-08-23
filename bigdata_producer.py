import os
import time
import sys
import glob
from kafka import KafkaProducer

# --- CONFIGURATION ---
# Point this to the PARENT folder containing Test001, Test002, etc.
DATASET_ROOT = r"C:\Users\satwika\OneDrive\Desktop\sem 6\Crowd_project\dataset\UCSDped2\Test"
KAFKA_TOPIC = os.getenv('KAFKA_FRAME_TOPIC', 'crowd-frames')
KAFKA_SERVER = os.getenv('KAFKA_BOOTSTRAP_SERVERS', 'localhost:9092')

# TARGET SIZE: 3 GB
TARGET_SIZE_BYTES = 3 * 1024 * 1024 * 1024 

def get_producer():
    try:
        return KafkaProducer(
            bootstrap_servers=[KAFKA_SERVER],
            value_serializer=lambda x: x # Raw bytes
        )
    except Exception as e:
        print(f"[!] Kafka Error: {e}")
        sys.exit(1)

def inject_data():
    producer = get_producer()
    
    # 1. Gather ALL files from ALL folders (Test001, Test002...)
    print(f"Scanning {DATASET_ROOT}...")
    # This pattern finds .tif files in any subfolder
    search_pattern = os.path.join(DATASET_ROOT, "*", "*.tif")
    all_files = sorted(glob.glob(search_pattern))
    
    if not all_files:
        print("[!] No files found. Check path.")
        return

    print(f"Found {len(all_files)} total images across all test folders.")
    
    total_bytes_sent = 0
    loop_count = 1
    
    print(f"--- STARTING INJECTION (Target: 3.0 GB) ---")
    
    # 2. Injection Loop
    while total_bytes_sent < TARGET_SIZE_BYTES:
        print(f"\n[Pass {loop_count}] Streaming full dataset...")
        
        for file_path in all_files:
            try:
                # Get folder name (e.g., Test002) and filename (001.tif)
                # We combine them so HDFS knows which folder it came from
                folder_name = os.path.basename(os.path.dirname(file_path))
                filename = os.path.basename(file_path)
                
                # Unique Key: loop1_Test002_001.tif
                unique_name = f"pass{loop_count}_{folder_name}_{filename}"
                
                # Read & Send
                with open(file_path, "rb") as f:
                    img_bytes = f.read()
                
                producer.send(KAFKA_TOPIC, key=unique_name.encode('utf-8'), value=img_bytes)
                
                total_bytes_sent += len(img_bytes)
                
                # Progress every ~50MB
                if total_bytes_sent % (50 * 1024 * 1024) < len(img_bytes):
                     print(f"  -> Total Sent: {total_bytes_sent / (1024*1024):.2f} MB")

                # Check limit inside the loop to stop exactly at 3GB
                if total_bytes_sent >= TARGET_SIZE_BYTES:
                    break

            except Exception as e:
                print(f"Error: {e}")

        loop_count += 1
        if total_bytes_sent >= TARGET_SIZE_BYTES:
            print("\n[SUCCESS] 3GB Target Reached!")
            break
            
    print(f"Final Total: {total_bytes_sent / (1024*1024*1024):.4f} GB")
    producer.close()

if __name__ == "__main__":
    inject_data()
