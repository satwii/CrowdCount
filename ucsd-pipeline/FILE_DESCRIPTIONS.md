# 📋 Complete File List & Descriptions

## ✅ REQUIRED FILES (9 files to download)

---

### 1️⃣ kafka_producer.py
**Purpose**: Streams UCSD anomaly detection frames from Kaggle to Kafka  
**Language**: Python  
**What it does**:
- Connects to Kaggle API (uses your credentials)
- Downloads UCSD dataset ZIP files to memory (NO local storage)
- Extracts video frames using OpenCV
- Encodes frames as base64 JPEG
- Sends to Kafka topic "ucsd-frames"

**Configuration**:
- Already set for `localhost:9092` (your Docker Kafka)
- No manual changes needed

---

### 2️⃣ StreamProcessor.scala
**Purpose**: Spark Streaming job to process frames  
**Language**: Scala  
**What it does**:
- Consumes frames from Kafka
- Decodes base64 images
- Resizes to 320x240
- Converts to grayscale
- Extracts features (mean, std, histogram, normalized pixels)
- Writes to HDFS as Parquet files

**Configuration**:
- ✅ **Pre-configured for your Docker setup**
- HDFS: `hdfs://namenode:9000` (your Docker namenode)
- Kafka: `localhost:9092`
- No manual changes needed

---

### 3️⃣ build.sbt
**Purpose**: Scala build configuration  
**Language**: SBT (Scala Build Tool)  
**What it does**:
- Defines project name and version
- Lists dependencies (Spark, Kafka, Hadoop)
- Configures assembly plugin for creating fat JAR

**Dependencies included**:
- Spark 3.3.0 (Core, SQL, Streaming)
- Kafka 0-10 connector
- Hadoop 3.3.1 client
- No changes needed

---

### 4️⃣ build.properties
**Purpose**: SBT version specification  
**Content**: `sbt.version=1.9.7`  
**What it does**:
- Tells SBT which version to use
- No changes needed

---

### 5️⃣ assembly.sbt
**Purpose**: SBT Assembly plugin  
**Content**: Plugin for building fat JARs  
**What it does**:
- Enables `sbt assembly` command
- Creates standalone JAR with all dependencies
- No changes needed

---

### 6️⃣ requirements.txt
**Purpose**: Python package dependencies  
**Language**: Python pip  
**Packages**:
```
kafka-python==2.0.2       # Kafka client
kaggle==1.5.16            # Kaggle API
opencv-python==4.8.1.78   # Video/image processing
numpy==1.24.3             # Array operations
python-dotenv==1.0.0      # Environment variables
```

**Installation**: `pip install -r requirements.txt`

---

### 7️⃣ run_producer.ps1
**Purpose**: PowerShell script to run Kafka producer  
**Language**: PowerShell  
**What it does**:
- Activates Python virtual environment
- Loads .env configuration
- Checks Docker containers are running
- Checks Kaggle credentials exist
- Runs kafka_producer.py

**Pre-configured for**:
- Windows PowerShell
- Docker Kafka at localhost:9092
- Your project structure
- No changes needed

---

### 8️⃣ run_processor.ps1
**Purpose**: PowerShell script to run Spark processor  
**Language**: PowerShell  
**What it does**:
- Checks Spark is installed
- Finds the assembled JAR file
- Loads .env configuration
- Verifies HDFS connectivity
- Creates HDFS directories if needed
- Runs spark-submit with correct parameters

**Pre-configured for**:
- Windows PowerShell
- Docker HDFS at namenode:9000
- Kafka at localhost:9092
- 2GB driver/executor memory
- No changes needed

---

### 9️⃣ monitor.bat
**Purpose**: Windows batch script to monitor pipeline  
**Language**: Windows Batch  
**What it does**:
- Shows HDFS status and disk usage
- Lists processed files in HDFS
- Shows Kafka topics and details
- Displays container status

**Commands included**:
- `hdfs dfs -ls` - List files
- `hdfs dfs -count` - Count files
- `hdfs dfs -du` - Disk usage
- `kafka-topics.sh --describe` - Topic details

---

## 📚 OPTIONAL DOCUMENTATION FILES (also available)

### WINDOWS_QUICK_START.md
Quick setup guide for Windows + Docker environment

### DOCKER_SETUP_GUIDE.md
Detailed Docker configuration and troubleshooting

### IMPLEMENTATION_GUIDE.md
Complete technical documentation with architecture details

### FILE_PACKAGE_README.md
Setup instructions and verification checklist

---

## 🎯 File Placement

All 9 core files go in:
```
C:\Users\satwika\OneDrive\Desktop\sem 6\Crowd_project\ucsd-pipeline\
```

After placing files, your directory should look like:
```
ucsd-pipeline/
├── kafka_producer.py          ← Download this
├── StreamProcessor.scala      ← Download this
├── build.sbt                  ← Download this
├── build.properties           ← Download this
├── assembly.sbt               ← Download this
├── requirements.txt           ← Download this
├── run_producer.ps1          ← Download this
├── run_processor.ps1         ← Download this
├── monitor.bat               ← Download this
└── .env                      ← You create this
```

---

## ✅ All Files Are Pre-Configured For:

- ✅ Windows PowerShell
- ✅ Docker HDFS (namenode:9000)
- ✅ Docker Kafka (localhost:9092)
- ✅ Your project path
- ✅ No local storage (all in-memory streaming)

**Just download, place in folder, and run!** 🚀

---

## 🔄 Build & Run Order

1. Download all 9 files → Place in `ucsd-pipeline` folder
2. `python -m venv venv` → Create Python environment
3. `.\venv\Scripts\Activate.ps1` → Activate it
4. `pip install -r requirements.txt` → Install Python packages
5. Setup Kaggle credentials → `~\.kaggle\kaggle.json`
6. Create `.env` file → Configuration
7. `sbt clean compile assembly` → Build Scala JAR
8. `.\run_producer.ps1` → Start producer (Terminal 1)
9. `.\run_processor.ps1` → Start processor (Terminal 2)
10. `.\monitor.bat` → Monitor progress (Terminal 3)

---

**All configurations match your Docker environment - no manual edits required!** ✅
