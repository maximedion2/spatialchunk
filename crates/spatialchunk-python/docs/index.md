# spatialchunk

Query zarr stores, icechunk repos and geoparquet files with SQL, with spatial
functions and spatial joins. spatialchunk runs on
[DataFusion](https://datafusion.apache.org/), and is self contained, it doesn't
depend on the `datafusion` Python package.

## Installation

```bash
pip install spatialchunk
```

Python 3.12 or later is required.

## Quick start

The average temperature in each county around the San Francisco bay area, from
the [ERA5](https://earthmover.io/) icechunk repo and the county polygons of
[Overture Maps](https://overturemaps.org/).

```python
from spatialchunk import SessionContext

ctx = SessionContext(
    config={"datafusion.optimizer.enable_join_dynamic_filter_pushdown": "true"}
)

ctx.register_geoparquet(
    "division_areas",
    "s3://overturemaps-us-west-2/release/2026-11-18.0/theme=divisions/type=division_area/",
    options={"s3.region": "us-west-2", "s3.anonymous": "true"},
)
ctx.register_icechunk(
    "era5",
    "s3://earthmover-icechunk-era5/icechunkV2",
    group="single/temporal",
    options={"s3.region": "us-east-1", "s3.anonymous": "true"},
)

df = ctx.sql("""
    WITH counties AS (
        SELECT names['primary'] AS name, geometry
        FROM division_areas
        WHERE subtype = 'county'
            AND class = 'land'
            AND bbox['xmin'] < -118
            AND bbox['xmax'] > -121
            AND bbox['ymin'] < 39
            AND bbox['ymax'] > 36
    ),
    temperature AS (
        SELECT
            latitude AS lat,
            shiftlongitude(longitude) AS lon,
            t2m AS temperature
        FROM era5
        WHERE valid_time = TIMESTAMP '2024-01-01T10:00:00'
    )
    SELECT c.name, avg(t.temperature) AS avg_temperature
    FROM counties c
    JOIN temperature t
        ON st_within(st_point(t.lon, t.lat, 'EPSG:4326'), c.geometry)
    GROUP BY c.name
    ORDER BY c.name
""")
df.to_pandas()
```

The results can also be passed to any library that accepts Arrow data, e.g.
`polars.from_arrow(df)`.

## Next steps

- [SQL](sql.md): the geometry types, the spatial functions and the spatial join.
- [Storage options](storage-options.md): accessing S3 and GCS.
- [API reference](api.md): the Python classes.
