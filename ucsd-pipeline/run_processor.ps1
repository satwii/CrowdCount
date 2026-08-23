# PowerShell script to run Spark Processor
# Run UCSD Anomaly Detection Spark Streaming Job

Write-Host "=========================================" -ForegroundColor Cyan
Write-Host "UCSD Anomaly Detection - Spark Processor" -ForegroundColor Cyan
Write-Host "=========================================" -ForegroundColor Cyan
Write-Host ""

# Check if Spark is installed
if (-Not (Get-Command spark-submit -ErrorAction SilentlyContinue)) {
    Write-Host "[ERROR] spark-submit not found!" -ForegroundColor Red
    Write-Host "Please install Apache Spark and add it to PATH" -ForegroundColor Yellow
    Write-Host "Download from: https://spark.apache.org/downloads.html" -ForegroundColor Yellow
    exit 1
}
Write-Host "[OK] Spark found: $(spark-submit --version 2>&1 | Select-String -Pattern 'version' | Select-Object -First 1)" -ForegroundColor Green

# Check if JAR file exists
$jarFile = Get-ChildItem -Path "target\scala-2.12" -Filter "*assembly*.jar" -Recurse | Select-Object -First 1

if (-Not $jarFile) {
    Write-Host "[ERROR] Assembly JAR not found!" -ForegroundColor Red
    Write-Host "Please build the project first: sbt clean compile assembly" -ForegroundColor Yellow
    exit 1
}
Write-Host "[OK] Found JAR: $($jarFile.Name)" -ForegroundColor Green

# Load environment variables from .env
if (Test-Path ".env") {
    Write-Host "[INFO] Loading configuration from .env..." -ForegroundColor Green
    Get-Content .env | ForEach-Object {
        if ($_ -match '^\s*([^#][^=]*)\s*=\s*(.*)$') {
            $name = $matches[1].Trim()
            $value = $matches[2].Trim()
            [Environment]::SetEnvironmentVariable($name, $value, "Process")
        }
    }
}

# Check Kafka connectivity
Write-Host "[INFO] Checking Kafka connectivity..." -ForegroundColor Green
$kafkaRunning = docker ps --filter "name=kafka" --filter "status=running" --format "{{.Names}}"
if (-Not $kafkaRunning) {
    Write-Host "[WARNING] Kafka container might not be running!" -ForegroundColor Yellow
}

# Check HDFS connectivity
Write-Host "[INFO] Checking HDFS connectivity..." -ForegroundColor Green
$hdfsCheck = docker exec namenode hdfs dfsadmin -report 2>&1
if ($LASTEXITCODE -ne 0) {
    Write-Host "[ERROR] Cannot connect to HDFS!" -ForegroundColor Red
    Write-Host "Please ensure namenode container is running" -ForegroundColor Yellow
    exit 1
}
Write-Host "[OK] HDFS is accessible" -ForegroundColor Green

# Verify HDFS directories exist
Write-Host "[INFO] Checking HDFS directories..." -ForegroundColor Green
docker exec namenode hdfs dfs -ls /data/ucsd-anomaly 2>&1 | Out-Null
if ($LASTEXITCODE -ne 0) {
    Write-Host "[WARNING] HDFS directories not found. Creating them..." -ForegroundColor Yellow
    docker exec namenode hdfs dfs -mkdir -p /data/ucsd-anomaly/processed
    docker exec namenode hdfs dfs -mkdir -p /data/ucsd-anomaly/checkpoint
    docker exec namenode hdfs dfs -chmod -R 777 /data/ucsd-anomaly
}
Write-Host "[OK] HDFS directories ready" -ForegroundColor Green

# Configuration
$kafkaServers = $env:KAFKA_BOOTSTRAP_SERVERS
if (-Not $kafkaServers) { $kafkaServers = "localhost:9092" }

$hdfsUri = $env:HDFS_URI
if (-Not $hdfsUri) { $hdfsUri = "hdfs://namenode:9000" }

$processedPath = "$hdfsUri/data/ucsd-anomaly/processed"
$checkpointPath = "$hdfsUri/data/ucsd-anomaly/checkpoint"

Write-Host ""
Write-Host "Configuration:" -ForegroundColor Cyan
Write-Host "  Kafka Servers: $kafkaServers" -ForegroundColor White
Write-Host "  HDFS URI: $hdfsUri" -ForegroundColor White
Write-Host "  Output Path: $processedPath" -ForegroundColor White
Write-Host "  Checkpoint: $checkpointPath" -ForegroundColor White
Write-Host ""

# Run Spark Submit
Write-Host "=========================================" -ForegroundColor Cyan
Write-Host "Starting Spark Streaming Job..." -ForegroundColor Cyan
Write-Host "=========================================" -ForegroundColor Cyan
Write-Host ""

# Set environment variables for Spark job
$env:KAFKA_BOOTSTRAP_SERVERS = $kafkaServers
$env:KAFKA_TOPIC = "ucsd-frames"
$env:HDFS_PROCESSED_PATH = $processedPath
$env:CHECKPOINT_PATH = $checkpointPath

# Run spark-submit
spark-submit `
    --class com.ucsd.anomaly.StreamProcessor `
    --master local[4] `
    --driver-memory 2g `
    --executor-memory 2g `
    --packages org.apache.spark:spark-sql-kafka-0-10_2.12:3.3.0 `
    --conf "spark.sql.streaming.checkpointLocation=$checkpointPath" `
    --conf "spark.driver.extraJavaOptions=-Dhdfs.namenode.uri=$hdfsUri" `
    --conf "spark.executor.extraJavaOptions=-Dhdfs.namenode.uri=$hdfsUri" `
    $jarFile.FullName

Write-Host ""
Write-Host "[INFO] Spark job completed" -ForegroundColor Green
