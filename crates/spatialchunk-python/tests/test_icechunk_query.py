# Licensed under the Apache License, Version 2.0 (the "License");
# you may not use this file except in compliance with the License.
# You may obtain a copy of the License at
#
#     http://www.apache.org/licenses/LICENSE-2.0
#
# Unless required by applicable law or agreed to in writing, software
# distributed under the License is distributed on an "AS IS" BASIS,
# WITHOUT WARRANTIES OR CONDITIONS OF ANY KIND, either express or implied.
# See the License for the specific language governing permissions and
# limitations under the License.

import icechunk
import numpy as np
import pytest
import zarr

from spatialchunk import SessionContext

LATS = np.arange(35.0, 44.0)
LONS = np.arange(-120.0, -111.0)


@pytest.fixture
def icechunk_repo(tmp_path):
    repo = icechunk.Repository.create(icechunk.local_filesystem_storage(str(tmp_path)))
    session = repo.writable_session("main")
    root = zarr.open_group(session.store, mode="w")

    lat = root.create_array(
        "lat", shape=(9,), chunks=(3,), dtype="float64", dimension_names=["lat"]
    )
    lat[:] = LATS
    lon = root.create_array(
        "lon", shape=(9,), chunks=(3,), dtype="float64", dimension_names=["lon"]
    )
    lon[:] = LONS
    data = root.create_array(
        "data",
        shape=(9, 9),
        chunks=(3, 3),
        dtype="float64",
        dimension_names=["lat", "lon"],
    )
    data[:] = np.arange(81.0).reshape(9, 9)

    session.commit("test data")
    return str(tmp_path)


# the first polygon contains the points at lat/lon indices 1 to 4, the second
# the ones at indices 5 to 8. both touch the center chunk, without sharing points.
def test_st_within_join(icechunk_repo):
    ctx = SessionContext()
    ctx.register_icechunk("zarr_table", icechunk_repo)

    query = """
        WITH polygons AS (
            SELECT st_geomfromwkt(wkt) AS geom
            FROM (VALUES
                ('POLYGON((-119.5 35.5, -115.5 35.5, -115.5 39.5, -119.5 39.5, -119.5 35.5))'),
                ('POLYGON((-115.5 39.5, -111.5 39.5, -111.5 43.5, -115.5 43.5, -115.5 39.5))')
            ) AS t(wkt)
        )
        SELECT z.data
        FROM polygons p
        JOIN zarr_table z
            ON st_within(st_point(z.lon, z.lat), p.geom)
    """
    result = ctx.sql(query).to_pandas()

    expected = [float(i * 9 + j) for i in range(1, 5) for j in range(1, 5)]
    expected += [float(i * 9 + j) for i in range(5, 9) for j in range(5, 9)]
    assert sorted(result["data"]) == sorted(expected)


def test_spatialchunk_options():
    ctx = SessionContext(config={"spatialchunk.prefer_spatial_join": "true"})
    ctx.sql("SET spatialchunk.prefer_spatial_join = false")
