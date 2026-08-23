print("1. Checking Python...")
try:
    import cv2
    import numpy
    print("   ✅ OpenCV and Numpy found.")
except ImportError as e:
    print(f"   ❌ Missing Library: {e}")

print("2. Checking PySpark...")
try:
    from pyspark.sql import SparkSession
    print("   ✅ PySpark found.")
except ImportError as e:
    print(f"   ❌ Missing PySpark: {e}")

print("3. Checking Java...")
import os
java_home = os.environ.get('JAVA_HOME')
print(f"   ℹ️ JAVA_HOME is: {java_home}")

print("End of test.")