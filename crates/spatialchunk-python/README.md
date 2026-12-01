# spatialchunk

Query zarr stores, icechunk repos and geoparquet files with SQL, with spatial
functions and spatial joins. Spatial joins can skip the chunks of zarr and
icechunk data, and the row groups of geoparquet files, that can't match, so only
a fraction of large datasets is read.

spatialchunk runs on [DataFusion](https://datafusion.apache.org/), and is self
contained, it doesn't depend on the `datafusion` Python package.

```bash
pip install spatialchunk
```

```python
from spatialchunk import SessionContext

ctx = SessionContext()
ctx.register_icechunk(
    "era5",
    "s3://earthmover-icechunk-era5/icechunkV2",
    group="single/temporal",
    options={"s3.region": "us-east-1", "s3.anonymous": "true"},
)
ctx.sql("SELECT latitude, longitude, t2m FROM era5 LIMIT 10").to_pandas()
```

See the [documentation](https://maximedion2.github.io/spatialchunk/) for the
spatial functions, spatial joins and storage options.
