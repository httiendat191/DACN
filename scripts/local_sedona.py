"""Local Spark/Sedona with project-scoped Java and jars."""
import os
import sys
from pathlib import Path
from importlib.metadata import version


def start(workers=4, reuse=False):
    from jdk4py import JAVA_HOME
    os.environ.update(JAVA_HOME=str(JAVA_HOME), PYSPARK_PYTHON=sys.executable,
                      SPARK_LOCAL_IP="127.0.0.1")
    from sedona.spark import SedonaContext
    jars = Path(sys.prefix)/'jars'
    config = (SedonaContext.builder().master(f"local[{workers}]").appName("Pedestrian routing")
              .config("spark.ui.enabled","false")
              .config("spark.python.worker.faulthandler.enabled","true")
              .config("spark.python.worker.reuse",str(reuse).lower())
              .config("spark.driver.host","127.0.0.1")
              .config("spark.driver.extraClassPath",str(jars/"*")).getOrCreate())
    config.sparkContext.setLogLevel("ERROR")
    return SedonaContext.create(config)


def verify(samples=()):
    spark = start()
    try:
        sc = spark.sparkContext
        result = dict(spark=spark.version,sedona=version('apache-sedona'),
                      java=sc._jvm.java.lang.System.getProperty('java.version'),
                      master=sc.master)
        if sc.parallelize(range(10),4).sum()!=45:
            raise RuntimeError("Python worker check failed")
        samples = [(0.,0.,3.,4.,6.,8.,5.),*samples]
        frame = spark.createDataFrame(samples,['x','y','ax','ay','bx','by','gap'])
        delta = frame.selectExpr("""abs(ST_Distance(ST_Point(x,y),
            ST_MakeLine(ST_Point(ax,ay), ST_Point(bx,by))) - gap) AS err""")
        errors = [r.err for r in delta.collect()]
        if len(errors)!=len(samples) or any(not 0<=e<=1e-6 for e in errors):
            raise RuntimeError("Sedona projection mismatch")
        result.update(checked=len(errors),max_error_m=max(errors))
        print(result,flush=True)
        return result
    finally:
        spark.stop()


if __name__=='__main__':
    verify()
