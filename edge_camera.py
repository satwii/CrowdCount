import os
import glob
import time
from kafka import KafkaProducer

# --- CONFIGURATION ---
# Point to the PARENT folder (Test), not the subfolder (Test001)
DATASET_ROOT = r"C:\Users\satwika\OneDrive\Desktop\sem 6\Crowd_project\dataset\UCSDped2\Test"
TOPIC = os.getenv("KAFKA_FRAME_TOPIC", "crowd-frames")
KAFKA_SERVER = os.getenv("KAFKA_BOOTSTRAP_SERVERS", "localhost:9092")
TARGET_SIZE_BYTES = 3 * 1024 * 1024 * 1024  # 3 GB Target

def get_producer():
    return KafkaProducer(
        bootstrap_servers=[KAFKA_SERVER],
        value_serializer=lambda x: x  # Send raw bytes
    )

def start_camera():
    producer = get_producer()
    
    # 1. SCAN EVERYTHING: Look inside Test001, Test002, etc.
    print(f"🔍 Scanning {DATASET_ROOT} for all folders...")
    # This pattern finds files like: .../Test/Test002/001.tif
    search_pattern = os.path.join(DATASET_ROOT, "*", "*.tif")
    all_files = sorted(glob.glob(search_pattern))
    
    if not all_files:
        print("❌ Error: No files found! Check your path.")
        return

    print(f"Camera Online. Found {len(all_files)} frames across all folders.")
    
    total_bytes_sent = 0
    loop_count = 1
    
    # 2. INJECTION LOOP
    while total_bytes_sent < TARGET_SIZE_BYTES:
        print(f"\n[Pass {loop_count}] Streaming full dataset...")
        
        for file_path in all_files:
            try:
                # Get folder name (e.g., Test002) and filename (001.tif)
                folder_name = os.path.basename(os.path.dirname(file_path))
                filename = os.path.basename(file_path)
                
                # Unique Key: pass1_Test002_001.tif
                # We include the folder name so we know where it came from
                unique_key = f"pass{loop_count}_{folder_name}_{filename}"
                
                # Read & Send
                with open(file_path, "rb") as f:
                    img_bytes = f.read()
                
                producer.send(TOPIC, key=unique_key.encode('utf-8'), value=img_bytes)
                
                total_bytes_sent += len(img_bytes)
                
                # Stop exactly at 3GB
                if total_bytes_sent >= TARGET_SIZE_BYTES:
                    break
                    
            except Exception as e:
                print(f"⚠️ Error sending {filename}: {e}")

        # Progress Report
        print(f"   -> Total Injected: {total_bytes_sent / (1024*1024):.2f} MB")
        
        loop_count += 1
        if total_bytes_sent >= TARGET_SIZE_BYTES:
            print("\n✅ TARGET REACHED: 3GB Injected.")
            break
            
    producer.close()

if __name__ == "__main__":
    start_camera()
