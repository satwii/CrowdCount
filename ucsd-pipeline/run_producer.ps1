# PowerShell script to run Kafka Producer
# Run UCSD Anomaly Detection Kafka Producer

Write-Host "=========================================" -ForegroundColor Cyan
Write-Host "UCSD Anomaly Detection - Kafka Producer" -ForegroundColor Cyan
Write-Host "=========================================" -ForegroundColor Cyan
Write-Host ""

# Check if virtual environment exists
if (-Not (Test-Path "venv\Scripts\Activate.ps1")) {
    Write-Host "[ERROR] Virtual environment not found!" -ForegroundColor Red
    Write-Host "Please run: python -m venv venv" -ForegroundColor Yellow
    exit 1
}

# Activate virtual environment
Write-Host "[INFO] Activating virtual environment..." -ForegroundColor Green
& .\venv\Scripts\Activate.ps1

# Check if .env file exists
if (-Not (Test-Path ".env")) {
    Write-Host "[WARNING] .env file not found!" -ForegroundColor Yellow
    Write-Host "Creating default .env file..." -ForegroundColor Yellow
    
    @"
# Kafka Configuration
KAFKA_BOOTSTRAP_SERVERS=localhost:9092
KAFKA_TOPIC=ucsd-frames

# HDFS Configuration
HDFS_URI=hdfs://namenode:9000
HDFS_PROCESSED_PATH=hdfs://namenode:9000/data/ucsd-anomaly/processed
CHECKPOINT_PATH=hdfs://namenode:9000/data/ucsd-anomaly/checkpoint

# Spark Configuration
SPARK_MASTER=local[4]
"@ | Out-File -FilePath ".env" -Encoding UTF8
}

# Load environment variables from .env
Write-Host "[INFO] Loading configuration from .env..." -ForegroundColor Green
Get-Content .env | ForEach-Object {
    if ($_ -match '^\s*([^#][^=]*)\s*=\s*(.*)$') {
        $name = $matches[1].Trim()
        $value = $matches[2].Trim()
        [Environment]::SetEnvironmentVariable($name, $value, "Process")
    }
}

# Check Kafka connectivity
Write-Host "[INFO] Checking Kafka connectivity..." -ForegroundColor Green
$kafkaRunning = docker ps --filter "name=kafka" --filter "status=running" --format "{{.Names}}"
if (-Not $kafkaRunning) {
    Write-Host "[ERROR] Kafka container is not running!" -ForegroundColor Red
    Write-Host "Please start Kafka: docker-compose -f docker-compose-kafka.yml up -d" -ForegroundColor Yellow
    exit 1
}
Write-Host "[OK] Kafka is running" -ForegroundColor Green

# Check Kaggle credentials
if (-Not (Test-Path "$env:USERPROFILE\.kaggle\kaggle.json")) {
    Write-Host "[ERROR] Kaggle credentials not found!" -ForegroundColor Red
    Write-Host "Please download kaggle.json from https://www.kaggle.com/account" -ForegroundColor Yellow
    Write-Host "And place it in: $env:USERPROFILE\.kaggle\" -ForegroundColor Yellow
    exit 1
}
Write-Host "[OK] Kaggle credentials found" -ForegroundColor Green

# Run the producer
Write-Host ""
Write-Host "=========================================" -ForegroundColor Cyan
Write-Host "Starting Kafka Producer..." -ForegroundColor Cyan
Write-Host "=========================================" -ForegroundColor Cyan
Write-Host ""

python kafka_producer.py

# Deactivate virtual environment
deactivate
