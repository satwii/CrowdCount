@echo off
REM Monitor UCSD Anomaly Detection Pipeline

echo =========================================
echo UCSD Anomaly Detection - Monitor
echo =========================================
echo.

echo === HDFS Status ===
docker exec -it namenode hdfs dfsadmin -report
echo.

echo === Processed Data ===
docker exec -it namenode hdfs dfs -ls -R /data/ucsd-anomaly/processed
echo.

echo === Data Count ===
docker exec -it namenode hdfs dfs -count /data/ucsd-anomaly/processed
echo.

echo === Disk Usage ===
docker exec -it namenode hdfs dfs -du -h /data/ucsd-anomaly
echo.

echo === Kafka Topics ===
docker exec -it kafka kafka-topics.sh --list --bootstrap-server localhost:9092
echo.

echo === Kafka Topic Details ===
docker exec -it kafka kafka-topics.sh --describe --topic ucsd-frames --bootstrap-server localhost:9092
echo.

echo === Container Status ===
docker ps --filter "name=namenode" --filter "name=kafka" --filter "name=zookeeper" --format "table {{.Names}}\t{{.Status}}\t{{.Ports}}"
echo.

pause
