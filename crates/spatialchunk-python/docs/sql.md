# SQL

Queries run on [DataFusion](https://datafusion.apache.org/), so everything in
DataFusion's [SQL reference](https://datafusion.apache.org/user-guide/sql/index.html)
is supported: the statements, the built-in functions, and the
[configuration settings](https://datafusion.apache.org/user-guide/configs.html),
set with `SET` or with the `config` of the `SessionContext`. On top of the formats
DataFusion reads, zarr stores and icechunk repos can be queried as tables, see
the `register_zarr` and `register_icechunk` methods, or
`CREATE EXTERNAL TABLE ... STORED AS ZARR_STORE` and `STORED AS ICECHUNK_REPO`.
This page covers what spatialchunk adds on top: the geometry and geography types,
the spatial functions, and the spatial join.

## Geometries and geographies

Geometries and geographies are stored as WKB in `Binary` or `BinaryView` columns,
labeled with the `geoarrow.wkb` Arrow extension type in the field's metadata
(`ARROW:extension:name`). The extension metadata (`ARROW:extension:metadata`)
holds the crs, and the edges for a geography.

- A **geometry** has planar edges, in any crs.
- A **geography** has spherical edges, its coordinates are longitude/latitude in
  `EPSG:4326`.

A plain binary column isn't treated as a geometry, the spatial functions reject it
when the query is planned. It needs to be labeled first, with `st_geomfromwkb`.
Geometry columns of geoparquet files are labeled when the table is registered,
with the crs from the geoparquet metadata (`EPSG:4326` when it's not set).

### Coordinate reference systems

A crs argument is a literal, either a string or an integer:

- `'EPSG:<code>'`, e.g. `'EPSG:4326'`, or just the code, `4326` or `'4326'`.
- `'WGS84'`.
- A proj string, e.g. `'+proj=longlat +datum=WGS84'`.

### Units

Distances and areas are in the units of the crs for geometries, and in meters
(square meters for areas) for geographies.

## Constructing geometries

| Function | Description |
|---|---|
| `st_geomfromwkb(wkb [, crs])` | Labels a WKB binary column as a geometry. The bytes are unchanged. |
| `st_geomfromwkt(wkt [, crs])` | Parses a WKT string column into a geometry. |
| `st_point(x, y [, crs])` | A point geometry from two `Float64` columns. |
| `st_makeline(point, point)` | A 2 point line string from two points, of the same type and crs. |
| `st_togeography(geo)` | Transforms a geometry to `EPSG:4326` and labels it as a geography. A geography is returned as is. |

```sql
SELECT st_togeography(st_point(lon, lat, 'EPSG:4326')) AS location FROM era5
```

## Functions

| Function | Geometry | Geography | Description |
|---|---|---|---|
| `st_setcrs(geom, crs)` | ✓ | | Sets the crs, replacing any existing one. The coordinates aren't transformed. |
| `st_transform(geom, crs)` | ✓ | | Transforms the coordinates to another crs. |
| `st_shiftlongitude(geom)` | ✓ | | Wraps the longitudes to -180..180. |
| `shiftlongitude(x)` | | | Wraps a `Float64` longitude to -180..180. |
| `st_area(geo)` | ✓ | ✓ | The area, as a `Float64`. |
| `st_distance(geo, geo)` | ✓ | ✓ | The minimum distance between two geos, as a `Float64`. |
| `st_buffer(geo, radius [, style])` | ✓ | ✓ | The polygon covering every point within `radius` of the geo. |
| `st_sector(point, radius, start, width [, points_per_degree])` | ✓ | ✓ | The circular sector around a point, from `start` to `start + width` degrees. |

The `style` of `st_buffer` is either an integer, the number of segments per
quarter circle, or a [PostGIS style string](https://postgis.net/docs/ST_Buffer.html),
with the `quad_segs`, `endcap`, `join`, `mitre_limit` and `side` parameters, e.g.
`'quad_segs=4 endcap=flat'`.

For a geography, `st_buffer` and `st_sector` can't extend more than about half
the earth's circumference (~20,000 km) from the geography's center, a larger
radius is an error.

`st_sector(point, radius, start, width [, points_per_degree])` is the circular
sector around a point, a "pie slice", from `start` to `start + width` degrees,
with `width` in (0, 360]. The angles are counter clockwise from the +x axis,
east for a geography, so `start` 90 points north. `points_per_degree`, an
integer literal, 10 by default, sets how many points approximate the arc. The
geo must be a point, any other geometry is an error. The sectors around points,
numbered, can be built with `generate_series`:

```sql
SELECT p.name, s.value AS slice, st_sector(p.geo, 10000, s.value * 10, 10) AS sector
FROM points p
CROSS JOIN generate_series(0, 35) AS s
```

## Spatial predicates

The predicates return a `Boolean`. Both operands must be the same type (both
geometries or both geographies), in the same crs.

| Function | Geometry | Geography | True when |
|---|---|---|---|
| `st_intersects(a, b)` | ✓ | ✓ | `a` and `b` share at least one point. |
| `st_within(a, b)` | ✓ | ✓ | `a` is inside `b`. |
| `st_contains(a, b)` | ✓ | ✓ | `b` is inside `a`. |
| `st_coveredby(a, b)` | ✓ | ✓ | No point of `a` is outside `b`. |
| `st_covers(a, b)` | ✓ | ✓ | No point of `b` is outside `a`. |
| `st_touches(a, b)` | ✓ | | `a` and `b` touch at their boundaries, without their interiors intersecting. |
| `st_dwithin(a, b, distance)` | ✓ | ✓ | `a` and `b` are within `distance` of each other. |

## Spatial joins

A join on a spatial predicate runs as a spatial join: the rows of one side are put
in a spatial index, and the rows of the other side are matched against it.

```sql
SELECT c.name, avg(t.temperature)
FROM counties c
JOIN temperature t
    ON st_within(st_point(t.lon, t.lat), c.geom)
GROUP BY c.name
```

A join runs as a spatial join when:

- It's an inner, left or right join.
- It's joined on one of the spatial predicates, with each operand referencing
  only one side of the join (in either order).
- It has no equality condition. With one, e.g. `ON a.id = b.id AND st_within(...)`,
  DataFusion runs a hash join on the equality, and the spatial predicate is
  applied as a filter, unless `spatialchunk.prefer_spatial_join` is set (see
  below). Other conditions in the `ON` clause are fine, they're applied as a
  filter on the matches.
- For `st_dwithin`, the distance is a literal.

The index is built from one side, the left one unless the sides are swapped (see
[Join order](#join-order)), and the other side is matched against it.

### Equality conditions

A hash join is usually the better choice when the equality alone narrows down the
matches, e.g. when the ids are mostly distinct. With few distinct ids, the spatial
predicate is evaluated on most pairs of rows, and the spatial join, which also
prunes the right side, is faster. To run joins with an equality condition as
spatial joins, the equality then being applied as a filter on the matches:

```python
ctx = SessionContext(config={"spatialchunk.prefer_spatial_join": "true"})
```

or `SET spatialchunk.prefer_spatial_join = true` in SQL.

### Pruning the right side

With `datafusion.optimizer.enable_join_dynamic_filter_pushdown` enabled, the spatial index is pushed down to the scan of the right side once
it's built. Zarr stores and icechunk repos then skip the chunks, and geoparquet
files the files and row groups, that can't match any geometry of the index. For
large datasets, this is often the difference between reading everything and
reading a small fraction of the data.

This works when the right side's operand of the predicate is built only from
operations whose bounds can be computed from the bounds of their inputs:

- A geometry or geography column.
- `st_point(x, y [, crs])`, where `x` and `y` can be any numeric expression of a
  single column each, e.g. `shiftlongitude(lon)`.
- `st_setcrs`, `st_buffer` and `st_sector`, with literal arguments other than the geo.
- `st_togeography`, of a geometry in `EPSG:4326` or of a geography.
- Casts.

Any other operation, e.g. `st_transform`, still gives the right results, but
nothing is pruned. For `st_dwithin`, the bounds are expanded by the distance.

For zarr stores and icechunk repos, the bounds of each chunk are computed from
the 1D coordinates it spans, e.g. the latitudes and longitudes of a lat/lon grid.
The 1D coordinates are read once, so checking a chunk against the index doesn't
read anything, only the chunks that can match are read. An operand that reads
other arrays, e.g. 2D coordinates, still prunes, but the arrays it reads are read
for every chunk to compute its bounds.

For geoparquet files, the bounds of the files and row groups come from the
geoparquet metadata and the parquet statistics, so the operand can only read a
single column, the geometry column.

### Join order

The sides of a spatial join can be swapped, so that the index is built from the
other side:

- A zarr store, an icechunk repo or geoparquet files on only one side is put on the
  right, so that it's pruned.
- Otherwise, if the number of rows of both sides is known, the smaller side is put
  on the left.
- Otherwise, the sides are kept as written.

The output columns are the same either way. To keep the sides as written, so that
the index is built from the table written on the left, disable the reordering
(`datafusion.optimizer.join_reordering`, enabled by default, it also applies to
DataFusion's other joins):

```python
ctx = SessionContext(config={"datafusion.optimizer.join_reordering": "false"})
```

## Filters on geoparquet files

A filter with a spatial predicate between a geometry column and a literal skips
the files and row groups of geoparquet files whose bounding box can't match:

```sql
SELECT * FROM division_areas
WHERE st_intersects(geometry, st_geomfromwkt('POLYGON((...))', 'EPSG:4326'))
```

It's also recommended to enable DataFusion's parquet filter pushdown,
`datafusion.execution.parquet.pushdown_filters`. The filters are then evaluated
while decoding, so the large columns, like the geometries, are only decoded for
the rows that pass the filters.
