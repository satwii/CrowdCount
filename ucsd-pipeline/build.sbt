import sbtassembly.AssemblyPlugin.autoImport._

name := "ucsd-anomaly-processor"
version := "1.0"
scalaVersion := "2.12.15"

// Spark dependencies (provided by cluster)
libraryDependencies ++= Seq(
  "org.apache.spark" %% "spark-core" % "3.3.0" % "provided",
  "org.apache.spark" %% "spark-sql" % "3.3.0" % "provided",
  "org.apache.spark" %% "spark-streaming" % "3.3.0" % "provided",
  "org.apache.spark" %% "spark-sql-kafka-0-10" % "3.3.0" % "provided",

  // Hadoop (provided)
  "org.apache.hadoop" % "hadoop-client" % "3.3.1" % "provided",
  "org.apache.hadoop" % "hadoop-hdfs" % "3.3.1" % "provided",

  // Utilities
  "com.typesafe" % "config" % "1.4.2"
)

// Assembly merge strategy (Spark-safe)
assembly / assemblyMergeStrategy := {
  case "module-info.class" =>
    MergeStrategy.discard
  case PathList("org", "apache", "spark", "unused", _*) =>
    MergeStrategy.first
  case PathList("META-INF", "services", _*) =>
    MergeStrategy.concat
  case PathList("META-INF", _*) =>
    MergeStrategy.discard
  case "reference.conf" | "application.conf" =>
    MergeStrategy.concat
  case _ =>
    MergeStrategy.first
}

// Exclude Spark & Hadoop from fat JAR
assembly / assemblyExcludedJars := {
  val cp = (assembly / fullClasspath).value
  cp.filter { jar =>
    jar.data.getName.startsWith("spark-") ||
    jar.data.getName.startsWith("hadoop-")
  }
}

// JVM options
javaOptions ++= Seq(
  "-Xms512M",
  "-Xmx2048M"
)
