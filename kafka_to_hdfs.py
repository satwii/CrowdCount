import os
from kafka import KafkaConsumer
import requests
import time
import json

# --- CONFIGURATION ---
# 1. TOPIC: Must match edge_camera.py exactly
KAFKA_TOPIC = os.getenv('KAFKA_FRAME_TOPIC', 'crowd-frames')
KAFKA_SERVER = os.getenv('KAFKA_BOOTSTRAP_SERVERS', 'localhost:9092')

# 2. HDFS CONFIG
NAMENODE_URL = os.getenv('WEBHDFS_NAMENODE_URL', 'http://localhost:9870')
WEBHDFS_BASE = f"{NAMENODE_URL}/webhdfs/v1"
HDFS_USER = 'root'
# 3. DIRECTORY: Must match where you are looking in the browser
TARGET_DIR = os.getenv('HDFS_RAW_PATH', '/user/crowd_project/raw_data')

print(f"--- CONNECTING TO KAFKA: {KAFKA_TOPIC} ---")
consumer = KafkaConsumer(
    KAFKA_TOPIC,  # Uses the variable above
    bootstrap_servers=[KAFKA_SERVER],
    auto_offset_reset='latest'
)
print(f"--- BRIDGE ACTIVE: WRITING TO {NAMENODE_URL}{TARGET_DIR} ---")

def write_to_hdfs(filename, data):
    full_path = f"{TARGET_DIR}/{filename}"
    
    # 1. INIT: Ask NameNode to create the file
    create_url = f"{WEBHDFS_BASE}{full_path}?op=CREATE&overwrite=true&user.name={HDFS_USER}&noredirect=false"
    
    try:
        r = requests.put(create_url, allow_redirects=False)
        
        # 2. HANDLE REDIRECT (The Docker vs Windows Fix)
        if r.status_code == 307:
            datanode_url = r.headers['Location']
            
            # FIX: Replace internal Docker IP with localhost so Windows can reach it
            if "localhost" not in datanode_url:
                parts = datanode_url.split('/')
                # parts[2] is "IP:PORT"
                ip_port = parts[2].split(':')
                ip_port[0] = 'localhost' 
                parts[2] = ':'.join(ip_port)
                datanode_url = '/'.join(parts)
            
            # 3. WRITE: Send data to the fixed DataNode URL
            r_final = requests.put(datanode_url, data=data, headers={'Content-Type': 'application/octet-stream'})
            
            if r_final.status_code == 201:
                print(f" [✓] Saved {filename}")
            else:
                print(f" [!] DataNode Write Failed: {r_final.status_code}")
                
        elif r.status_code == 201:
            print(f" [✓] Saved {filename} (Direct)")
        else:
            print(f" [!] NameNode Request Failed: {r.status_code} - {r.text}")
            
    except Exception as e:
        print(f" [!] Connection Error: {e}")

# --- MAIN LOOP ---
for message in consumer:
    # 4. RETRIEVE FILENAME: Get the actual name sent by edge_camera.py
    if message.key is None:
        
        # Fallback if key is missing
        filename = f"frame_{int(time.time()*1000)}.tif"
    else:
        filename = message.key.decode('utf-8')
        
    write_to_hdfs(filename, message.value)
