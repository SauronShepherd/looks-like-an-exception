from pyspark.sql import SparkSession
from pyspark.sql import functions as F
import time

# --------------------------------
# CONFIG
# --------------------------------
OUTPUT_PATH = "data"

spark = (
    SparkSession.builder
                .config("spark.driver.extraJavaOptions", "-agentlib:jdwp=transport=dt_socket,server=y,suspend=y,address=5005")
                .getOrCreate()
)

spark.sparkContext.setLogLevel("WARN")

start_all = time.time()

# --------------------------------
# 1. Create large DF safely
# --------------------------------
print("Creating large DataFrame...")
ROW_COUNT = spark.sparkContext.defaultParallelism * 10_000_000

df = spark.range(ROW_COUNT).selectExpr(
    "1 as id",
    "'Tutankhamun' as name",
    "'18th Dynasty' as dynasty",
    "'1332 BC' as reign_start",
    "'1323 BC' as reign_end",
    "'1341 BC' as birth_year",
    "'1323 BC' as death_year",
    "'Valley of the Kings' as burial_site"
)

# --------------------------------
# 2. Write to CSV
# --------------------------------
print("Writing CSV...")

df.write.mode("overwrite").option("header", True).option("compression", "gzip").csv(OUTPUT_PATH)

# --------------------------------
# 3. Read back CSV (no inference!)
# --------------------------------
print("Reading CSV back...")

t3 = time.time()

df3 = spark.read.csv(OUTPUT_PATH, multiLine=False, header=True, inferSchema=True)

# --------------------------------
# 4. Add some calculations
# --------------------------------
print("Adding some calculations...")

# Helper expression: convert "1332 BC" -> -1332
def bc_to_int(col):
    return -F.regexp_replace(col, " BC", "").cast("int")

df4 = (
    df3
    # Convert BC-string years into integers
    .withColumn("reign_start_int", bc_to_int(F.col("reign_start")))
    .withColumn("reign_end_int", bc_to_int(F.col("reign_end")))
    .withColumn("birth_year_int", bc_to_int(F.col("birth_year")))
    .withColumn("death_year_int", bc_to_int(F.col("death_year")))

    # Compute durations
    .withColumn("reign_duration", F.col("reign_end_int") - F.col("reign_start_int") + F.lit(1))
    .withColumn("age_at_death_calc", F.col("death_year_int") - F.col("birth_year_int") + F.lit(1))
)

df4.cache().show(1, truncate=False)

# --------------------------------
# 5. No-op write
# --------------------------------
print("Doing noop write...")

df4.write.format("noop").mode("overwrite").option("header", True).save()

# --------------------------------
# TOTAL
# --------------------------------
print("\nTotal runtime:", time.time() - start_all)

spark.stop()
