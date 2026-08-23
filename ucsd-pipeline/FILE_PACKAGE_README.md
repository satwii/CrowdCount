# 📦 UCSD Anomaly Pipeline - Complete File Package

## ✅ Your System Configuration
- **OS**: Windows
- **HDFS**: Running in Docker (namenode:9000, datanode)
- **Kafka**: Running in Docker (localhost:9092)
- **Project Path**: C:\Users\satwika\OneDrive\Desktop\sem 6\Crowd_project

---

## 📁 Files Included

### Core Application Files
1. ✅ **kafka_producer.py** - Streams frames from Kaggle to Kafka
2. ✅ **StreamProcessor.scala** - Spark job for preprocessing (configured for namenode:9000)
3. ✅ **build.sbt** - Scala build configuration
4. ✅ **build.properties** - SBT version (1.9.7)
5. ✅ **assembly.sbt** - Assembly plugin for building JAR
6. ✅ **requirements.txt** - Python dependencies

### Execution Scripts (Windows PowerShell)
7. ✅ **run_producer.ps1** - Runs Kafka producer
8. ✅ **run_processor.ps1** - Runs Spark processor
9. ✅ **monitor.bat** - Monitors pipeline progress

---

## 🚀 Quick Setup Steps

### 1. Create Project Directory
```powershell
cd "C:\Users\satwika\OneDrive\Desktop\sem 6\Crowd_project"
mkdir ucsd-pipeline
cd ucsd-pipeline
```

### 2. Place All Downloaded Files
Copy all 9 files into the `ucsd-pipeline` folder

### 3. Create HDFS Directories
```powershell
docker exec -it namenode hdfs dfs -mkdir -p /data/ucsd-anomaly/raw
docker exec -it namenode hdfs dfs -mkdir -p /data/ucsd-anomaly/processed
docker exec -it namenode hdfs dfs -mkdir -p /data/ucsd-anomaly/checkpoint
docker exec -it namenode hdfs dfs -chmod -R 777 /data/ucsd-anomaly
```

### 4. Setup Python Environment
```powershell
python -m venv venv
.\venv\Scripts\Activate.ps1
pip install -r requirements.txt
```

### 5. Setup Kaggle Credentials
```powershell
mkdir $env:USERPROFILE\.kaggle
# Download kaggle.json from https://www.kaggle.com/account
move $env:USERPROFILE\Downloads\kaggle.json $env:USERPROFILE\.kaggle\
```

### 6. Create .env Configuration
```powershell
@"
KAFKA_BOOTSTRAP_SERVERS=localhost:9092
KAFKA_TOPIC=ucsd-frames
HDFS_URI=hdfs://namenode:9000
HDFS_PROCESSED_PATH=hdfs://namenode:9000/data/ucsd-anomaly/processed
CHECKPOINT_PATH=hdfs://namenode:9000/data/ucsd-anomaly/checkpoint
SPARK_MASTER=local[4]
"@ | Out-File -FilePath ".env" -Encoding UTF8
```

### 7. Build Scala Project
```powershell
# Install SBT first if needed: choco install sbt
sbt clean compile assembly
```

### 8. Install Apache Spark
Download Spark 3.3.x from https://spark.apache.org/downloads.html
Extract and add to PATH

### 9. Run the Pipeline

**Terminal 1 - Producer:**
```powershell
.\run_producer.ps1
```

**Terminal 2 - Processor:**
```powershell
.\run_processor.ps1
```

**Terminal 3 - Monitor:**
```powershell
.\monitor.bat
```

---

## 🔧 Configuration Details

### HDFS Paths (configured for your Docker setup)
- Namenode: `hdfs://namenode:9000`
- Raw data: `/data/ucsd-anomaly/raw`
- Processed data: `/data/ucsd-anomaly/processed`
- Checkpoint: `/data/ucsd-anomaly/checkpoint`

### Kafka Configuration
- Bootstrap servers: `localhost:9092`
- Topic: `ucsd-frames`
- Partitions: 3
- Max message size: 10MB

### Spark Configuration
- Master: `local[4]` (4 cores)
- Driver memory: 2GB
- Executor memory: 2GB

---

## ✅ Verification Checklist

Before running:
- [ ] All 4 Docker containers running (namenode, datanode, kafka, zookeeper)
- [ ] HDFS directories created
- [ ] Python venv activated with dependencies installed
- [ ] Kaggle credentials at `~\.kaggle\kaggle.json`
- [ ] `.env` file created
- [ ] JAR file built: `target\scala-2.12\*assembly*.jar`
- [ ] Spark installed and in PATH

---

## 📊 Expected Output

### Producer
```
[OK] Kafka is running
[OK] Kaggle credentials found
Starting UCSD dataset streaming from Kaggle...
Processing: UCSD_Anomaly_Dataset.v1.zip
  Processed 50 frames from Train001
  Processed 100 frames from Train001
```

### Processor
```
Starting UCSD Anomaly Frame Processor...
Stream processing started. Waiting for data...
Processed 100 rows, Rate: 10.5 rows/sec
```

### HDFS Output
```
/data/ucsd-anomaly/processed/
├── label=train/
│   └── source_video=Train001/
│       └── part-00000.snappy.parquet
└── label=test/
```

---

## 🐛 Troubleshooting

**Issue: Cannot connect to namenode**
```powershell
# Add to hosts file (as Administrator)
notepad C:\Windows\System32\drivers\etc\hosts
# Add: 127.0.0.1 namenode
```

**Issue: Kafka connection refused**
```powershell
docker restart kafka
docker logs kafka
```

**Issue: Out of memory**
Edit `run_processor.ps1`, increase memory to 4GB

---

## 📚 Documentation Files Also Included

- `WINDOWS_QUICK_START.md` - Detailed Windows setup guide
- `DOCKER_SETUP_GUIDE.md` - Docker-specific documentation
- `IMPLEMENTATION_GUIDE.md` - Full technical documentation

---

**All files are configured for your Windows + Docker environment!**
**No manual edits needed - ready to use!** 🎉
