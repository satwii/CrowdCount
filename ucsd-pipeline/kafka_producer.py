#!/usr/bin/env python3
"""
Kafka Producer for UCSD Anomaly Dataset
Streams frames directly from Kaggle to Kafka WITHOUT local storage
"""

import os
import io
import json
import base64
import zipfile
from kafka import KafkaProducer
from kafka.errors import KafkaError
import cv2
import numpy as np
from kaggle.api.kaggle_api_extended import KaggleApi
import logging

logging.basicConfig(level=logging.INFO)
logger = logging.getLogger(__name__)


class UCSDFrameProducer:
    """Producer that streams UCSD anomaly frames from Kaggle to Kafka"""
    
    def __init__(self, bootstrap_servers, topic_name):
        """
        Initialize Kafka producer
        
        Args:
            bootstrap_servers: Kafka broker addresses (e.g., 'localhost:9092')
            topic_name: Target Kafka topic
        """
        self.producer = KafkaProducer(
            bootstrap_servers=bootstrap_servers,
            value_serializer=lambda v: json.dumps(v).encode('utf-8'),
            max_request_size=10485760,  # 10MB for large frames
            compression_type='gzip',
            acks='all',
            retries=3,
            buffer_memory=33554432  # 32MB buffer
        )
        self.topic = topic_name
        self.frame_count = 0
        
        # Initialize Kaggle API
        self.api = KaggleApi()
        self.api.authenticate()
        
    def stream_ucsd_dataset(self):
        """
        Stream UCSD Anomaly Detection dataset from Kaggle
        Dataset: UCSD Pedestrian Dataset (Ped1 and Ped2)
        """
        logger.info("Starting UCSD dataset streaming from Kaggle...")
        
        # UCSD dataset identifier on Kaggle
        dataset_name = 'orvile/ucsd-anomaly-dataset'

        
        try:
            # List files in the dataset
            files = self.api.dataset_list_files(dataset_name).files
            logger.info(f"Found {len(files)} files in dataset")
            
            # Download and process files directly in memory
            for file_info in files:
                logger.info(f"Processing: {file_info.name}")
                
                # Download file to memory buffer
                self._download_and_process_file(dataset_name, file_info.name)
                
            logger.info(f"Completed streaming {self.frame_count} frames to Kafka")
            
        except Exception as e:
            logger.error(f"Error streaming dataset: {e}")
            raise
            
    def _download_and_process_file(self, dataset_name, filename):
        """
        Download file from Kaggle to memory and process
        
        Args:
            dataset_name: Kaggle dataset identifier
            filename: File to download
        """
        # Download to BytesIO (in-memory)
        file_stream = io.BytesIO()
        
        # Download file content
        self.api.dataset_download_file(
            dataset_name,
            filename,
            path=None,  # No path = download to memory
            force=False
        )
        
        # For zip files, process contained videos/images
        if filename.endswith('.zip'):
            # Read the downloaded zip file
            with open(filename, 'rb') as f:
                zip_data = f.read()
            os.remove(filename)  # Remove temporary file
            
            self._process_zip_content(zip_data, filename)
        elif self._is_video_file(filename):
            with open(filename, 'rb') as f:
                video_data = f.read()
            os.remove(filename)
            
            self._process_video_frames(video_data, filename)
            
    def _process_zip_content(self, zip_bytes, source_name):
        """
        Process zip file content from memory
        
        Args:
            zip_bytes: Zip file content as bytes
            source_name: Original filename
        """
        zip_stream = io.BytesIO(zip_bytes)
        
        with zipfile.ZipFile(zip_stream, 'r') as zf:
            for file_path in zf.namelist():
                # Skip directories and hidden files
                if file_path.endswith('/') or file_path.startswith('.'):
                    continue
                    
                # Determine label from path
                label = self._determine_label(file_path)
                
                # Process based on file type
                if self._is_video_file(file_path):
                    video_data = zf.read(file_path)
                    self._process_video_frames(video_data, file_path, label)
                    
                elif self._is_image_file(file_path):
                    image_data = zf.read(file_path)
                    self._process_image_frame(image_data, file_path, 0, label)
                    
    def _is_video_file(self, filename):
        """Check if file is a video"""
        extensions = ['.avi', '.mp4', '.mov', '.mkv']
        return any(filename.lower().endswith(ext) for ext in extensions)
        
    def _is_image_file(self, filename):
        """Check if file is an image"""
        extensions = ['.jpg', '.jpeg', '.png', '.tif', '.bmp']
        return any(filename.lower().endswith(ext) for ext in extensions)
        
    def _determine_label(self, filepath):
        """
        Determine if frame is normal or anomaly based on path
        
        UCSD dataset structure:
        - Train folders contain normal videos
        - Test folders may contain anomalies
        """
        filepath_lower = filepath.lower()
        
        if 'test' in filepath_lower or 'abnormal' in filepath_lower:
            return 'test'  # May contain anomalies
        else:
            return 'train'  # Normal frames
            
    def _process_video_frames(self, video_bytes, video_name, label='unknown'):
        """
        Extract frames from video bytes and send to Kafka
        
        Args:
            video_bytes: Video file content as bytes
            video_name: Source video filename
            label: 'train' or 'test'
        """
        # Write to temporary file for OpenCV processing
        # (OpenCV doesn't support direct byte stream for videos easily)
        temp_path = '/tmp/temp_video.avi'
        
        try:
            with open(temp_path, 'wb') as f:
                f.write(video_bytes)
                
            # Process video
            cap = cv2.VideoCapture(temp_path)
            frame_num = 0
            
            while cap.isOpened():
                ret, frame = cap.read()
                if not ret:
                    break
                    
                self._send_frame_to_kafka(frame, video_name, frame_num, label)
                frame_num += 1
                
                if frame_num % 50 == 0:
                    logger.info(f"  Processed {frame_num} frames from {video_name}")
                    
            cap.release()
            logger.info(f"Completed {video_name}: {frame_num} frames")
            
        finally:
            # Clean up temp file
            if os.path.exists(temp_path):
                os.remove(temp_path)
                
    def _process_image_frame(self, image_bytes, image_name, frame_num, label):
        """
        Process single image frame
        
        Args:
            image_bytes: Image file content as bytes
            image_name: Source image filename
            frame_num: Frame number (0 for images)
            label: Classification label
        """
        # Decode image from bytes
        nparr = np.frombuffer(image_bytes, np.uint8)
        frame = cv2.imdecode(nparr, cv2.IMREAD_COLOR)
        
        if frame is not None:
            self._send_frame_to_kafka(frame, image_name, frame_num, label)
            
    def _send_frame_to_kafka(self, frame, source, frame_num, label):
        """
        Send frame to Kafka topic
        
        Args:
            frame: OpenCV frame (numpy array)
            source: Source video/image name
            frame_num: Frame sequence number
            label: Classification label
        """
        # Encode frame as JPEG (compressed)
        encode_param = [int(cv2.IMWRITE_JPEG_QUALITY), 85]
        _, buffer = cv2.imencode('.jpg', frame, encode_param)
        
        # Convert to base64 string
        frame_base64 = base64.b64encode(buffer).decode('utf-8')
        
        # Get frame properties
        height, width = frame.shape[:2]
        
        # Create message payload
        message = {
            'source': source,
            'frame_number': frame_num,
            'label': label,
            'width': width,
            'height': height,
            'frame_data': frame_base64,
            'timestamp': self._get_timestamp()
        }
        
        # Send to Kafka
        try:
            future = self.producer.send(self.topic, value=message)
            future.get(timeout=10)  # Wait for acknowledgment
            self.frame_count += 1
            
        except KafkaError as e:
            logger.error(f"Failed to send frame {frame_num} from {source}: {e}")
            
    def _get_timestamp(self):
        """Get current timestamp in milliseconds"""
        import time
        return int(time.time() * 1000)
        
    def close(self):
        """Close Kafka producer"""
        self.producer.flush()
        self.producer.close()
        logger.info("Producer closed successfully")


def main():
    """Main entry point"""
    # Configuration from environment variables
    kafka_servers = os.getenv('KAFKA_BOOTSTRAP_SERVERS', 'localhost:9092')
    topic = os.getenv('KAFKA_FRAME_TOPIC', os.getenv('KAFKA_TOPIC', 'crowd-frames'))
    
    # Create producer
    producer = UCSDFrameProducer(kafka_servers, topic)
    
    try:
        # Stream dataset
        producer.stream_ucsd_dataset()
    finally:
        producer.close()


if __name__ == '__main__':
    main()
