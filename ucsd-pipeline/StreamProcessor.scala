package com.ucsd.anomaly

import org.apache.spark.sql.{DataFrame, SparkSession}
import org.apache.spark.sql.functions._
import org.apache.spark.sql.types._
import org.apache.spark.sql.streaming.Trigger
import java.util.Base64
import java.awt.image.BufferedImage
import javax.imageio.ImageIO
import java.io.ByteArrayInputStream

/**
 * Main Spark Streaming Application
 * Consumes frames from Kafka, preprocesses them, and writes to HDFS
 */
object StreamProcessor {
  
  def main(args: Array[String]): Unit = {
    // Configuration
    val kafkaBootstrapServers = sys.env.getOrElse("KAFKA_BOOTSTRAP_SERVERS", "localhost:9092")
    val kafkaTopic = sys.env.getOrElse("KAFKA_FRAME_TOPIC", 
      sys.env.getOrElse("KAFKA_TOPIC", "crowd-frames"))
    val hdfsProcessedPath = sys.env.getOrElse("HDFS_PROCESSED_PATH", 
                                               "hdfs://namenode:9000/user/crowd_project/silver_index")
    val checkpointPath = sys.env.getOrElse("CHECKPOINT_PATH",
                                            "hdfs://namenode:9000/user/crowd_project/checkpoints/scala-preprocessor")
    
    // Create Spark Session
    val spark = SparkSession.builder()
      .appName("UCSD Anomaly Frame Processor")
      .config("spark.sql.streaming.checkpointLocation", checkpointPath)
      .getOrCreate()
    
    import spark.implicits._
    
    println("Starting UCSD Anomaly Frame Processor...")
    println(s"Kafka Servers: $kafkaBootstrapServers")
    println(s"Kafka Topic: $kafkaTopic")
    println(s"HDFS Output: $hdfsProcessedPath")
    
    // Define schema for Kafka messages
    val frameSchema = new StructType()
      .add("source", StringType)
      .add("frame_number", IntegerType)
      .add("label", StringType)
      .add("width", IntegerType)
      .add("height", IntegerType)
      .add("frame_data", StringType)
      .add("timestamp", LongType)
    
    // Read from Kafka
    val kafkaStream = spark.readStream
      .format("kafka")
      .option("kafka.bootstrap.servers", kafkaBootstrapServers)
      .option("subscribe", kafkaTopic)
      .option("startingOffsets", "earliest")
      .option("maxOffsetsPerTrigger", 100)  // Process 100 frames at a time
      .option("failOnDataLoss", "false")
      .load()
    
    // Parse JSON messages
    val parsedFrames = kafkaStream
      .selectExpr("CAST(value AS STRING) as json")
      .select(from_json($"json", frameSchema).as("data"))
      .select("data.*")
    
    // Preprocess frames
    val preprocessor = new FramePreprocessor(spark)
    val processedFrames = preprocessor.preprocessFrames(parsedFrames)
    
    // Write to HDFS in Parquet format (partitioned by label)
    val query = processedFrames.writeStream
      .outputMode("append")
      .format("parquet")
      .option("path", hdfsProcessedPath)
      .option("checkpointLocation", checkpointPath)
      .partitionBy("label", "source_video")
      .trigger(Trigger.ProcessingTime("10 seconds"))  // Micro-batch every 10 seconds
      .start()
    
    println("Stream processing started. Waiting for data...")
    
    // Monitor progress
    while (query.isActive) {
      Thread.sleep(10000)
      val progress = query.lastProgress
      if (progress != null) {
        println(s"Processed ${progress.numInputRows} rows, " +
                s"Rate: ${progress.processedRowsPerSecond} rows/sec")
      }
    }
    
    query.awaitTermination()
  }
}


/**
 * Frame Preprocessor
 * Handles all preprocessing operations on video frames
 */
class FramePreprocessor(spark: SparkSession) extends Serializable {
  
  import spark.implicits._
  
  /**
   * Main preprocessing pipeline
   */
  def preprocessFrames(frames: DataFrame): DataFrame = {
    // Register UDFs
    val decodeAndExtractFeaturesUDF = udf(decodeAndExtractFeatures _)
    val normalizePixelsUDF = udf(normalizePixels _)
    
    frames
      // Decode base64 and extract features
      .withColumn("features", decodeAndExtractFeaturesUDF($"frame_data", $"width", $"height"))
      
      // Explode features into separate columns
      .withColumn("mean_intensity", $"features.mean_intensity")
      .withColumn("std_intensity", $"features.std_intensity")
      .withColumn("normalized_pixels", $"features.normalized_pixels")
      .withColumn("grayscale_histogram", $"features.grayscale_histogram")
      
      // Add metadata
      .withColumn("processing_timestamp", current_timestamp())
      .withColumn("frame_id", concat($"source", lit("_"), $"frame_number"))
      .withColumn("source_video", 
                  regexp_extract($"source", """([^/]+)\.[^.]+$""", 1))
      
      // Resize info
      .withColumn("resized_width", lit(320))
      .withColumn("resized_height", lit(240))
      
      // Drop raw frame data to save space
      .drop("frame_data", "features")
      
      // Select final columns
      .select(
        "frame_id",
        "source",
        "source_video",
        "frame_number",
        "label",
        "width",
        "height",
        "resized_width",
        "resized_height",
        "mean_intensity",
        "std_intensity",
        "normalized_pixels",
        "grayscale_histogram",
        "timestamp",
        "processing_timestamp"
      )
  }
  
  /**
   * Decode base64 image and extract features
   */
  def decodeAndExtractFeatures(
    base64Data: String,
    width: Int,
    height: Int
  ): FeatureSet = {
    try {
      // Decode base64
      val imageBytes = Base64.getDecoder.decode(base64Data)
      val bis = new ByteArrayInputStream(imageBytes)
      val image = ImageIO.read(bis)
      bis.close()
      
      if (image == null) {
        return FeatureSet(0.0, 0.0, Array(), Array())
      }
      
      // Resize to standard size (320x240)
      val resized = resizeImage(image, 320, 240)
      
      // Convert to grayscale
      val grayscale = convertToGrayscale(resized)
      
      // Extract features
      val pixels = extractPixels(grayscale)
      val (mean, std) = calculateStatistics(pixels)
      val normalized = normalizePixels(pixels)
      val histogram = calculateHistogram(pixels)
      
      FeatureSet(mean, std, normalized, histogram)
      
    } catch {
      case e: Exception =>
        println(s"Error processing frame: ${e.getMessage}")
        FeatureSet(0.0, 0.0, Array(), Array())
    }
  }
  
  /**
   * Resize image to target dimensions
   */
  def resizeImage(img: BufferedImage, targetWidth: Int, targetHeight: Int): BufferedImage = {
    val resized = new BufferedImage(targetWidth, targetHeight, BufferedImage.TYPE_BYTE_GRAY)
    val g = resized.createGraphics()
    g.drawImage(img, 0, 0, targetWidth, targetHeight, null)
    g.dispose()
    resized
  }
  
  /**
   * Convert image to grayscale
   */
  def convertToGrayscale(img: BufferedImage): BufferedImage = {
    val grayscale = new BufferedImage(
      img.getWidth,
      img.getHeight,
      BufferedImage.TYPE_BYTE_GRAY
    )
    val g = grayscale.createGraphics()
    g.drawImage(img, 0, 0, null)
    g.dispose()
    grayscale
  }
  
  /**
   * Extract pixel values from image
   */
  def extractPixels(img: BufferedImage): Array[Double] = {
    val width = img.getWidth
    val height = img.getHeight
    val pixels = Array.ofDim[Double](width * height)
    
    var idx = 0
    for (y <- 0 until height; x <- 0 until width) {
      val rgb = img.getRGB(x, y)
      val gray = rgb & 0xFF  // Get blue channel (grayscale)
      pixels(idx) = gray.toDouble
      idx += 1
    }
    pixels
  }
  
  /**
   * Calculate mean and standard deviation
   */
  def calculateStatistics(pixels: Array[Double]): (Double, Double) = {
    if (pixels.isEmpty) return (0.0, 0.0)
    
    val mean = pixels.sum / pixels.length
    val variance = pixels.map(p => math.pow(p - mean, 2)).sum / pixels.length
    val std = math.sqrt(variance)
    
    (mean, std)
  }
  
  /**
   * Normalize pixel values to [0, 1]
   */
  def normalizePixels(pixels: Array[Double]): Array[Double] = {
    pixels.map(_ / 255.0)
  }
  
  /**
   * Calculate grayscale histogram (256 bins)
   */
  def calculateHistogram(pixels: Array[Double]): Array[Int] = {
    val histogram = Array.fill(256)(0)
    pixels.foreach { pixel =>
      val bin = math.min(pixel.toInt, 255)
      histogram(bin) += 1
    }
    histogram
  }
}


/**
 * Case class for extracted features
 */
case class FeatureSet(
  mean_intensity: Double,
  std_intensity: Double,
  normalized_pixels: Array[Double],
  grayscale_histogram: Array[Int]
)
