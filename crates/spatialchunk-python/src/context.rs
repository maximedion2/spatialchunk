// Licensed under the Apache License, Version 2.0 (the "License");
// you may not use this file except in compliance with the License.
// You may obtain a copy of the License at
//
//     http://www.apache.org/licenses/LICENSE-2.0
//
// Unless required by applicable law or agreed to in writing, software
// distributed under the License is distributed on an "AS IS" BASIS,
// WITHOUT WARRANTIES OR CONDITIONS OF ANY KIND, either express or implied.
// See the License for the specific language governing permissions and
// limitations under the License.

use std::collections::HashMap;
use std::sync::Arc;

use arrow::array::RecordBatchReader;
use arrow::ffi_stream::ArrowArrayStreamReader;
use arrow::pyarrow::FromPyArrow;
use datafusion::datasource::listing::ListingTableUrl;
use datafusion::datasource::MemTable;
use datafusion::prelude::{SessionConfig, SessionContext};
use pyo3::prelude::*;
use spatialchunk::geospatial::{RegisterGeoParquet, SpatialchunkOptions};
use spatialchunk::table::{IcechunkUrlBuilder, IcechunkVersion, RegisterZarr, ZarrUrlBuilder};
use spatialchunk::zarr_session_context_with_config;

use crate::dataframe::PyDataFrame;
use crate::utils::{to_py_err, wait_for_future};

/// The entry point to register tables and run SQL queries.
///
/// The context is set up to query zarr stores, icechunk repos and geoparquet
/// files, with the spatial functions and the spatial join, see [SQL](sql.md).
/// Tables are registered with the `register_*` methods, or with a
/// `CREATE EXTERNAL TABLE ... STORED AS ZARR_STORE`, `ICECHUNK_REPO` or
/// `PARQUET` statement.
///
/// Args:
///     config: DataFusion configuration settings, e.g.
///         `{"datafusion.execution.target_partitions": "8"}`, see DataFusion's
///         [configuration settings](https://datafusion.apache.org/user-guide/configs.html).
///         Settings can also be changed later, with a `SET` statement.
#[pyclass(name = "SessionContext", module = "spatialchunk._internal", frozen)]
pub struct PySessionContext {
    ctx: SessionContext,
}

#[pymethods]
impl PySessionContext {
    #[new]
    #[pyo3(signature = (config=None))]
    fn new(config: Option<HashMap<String, String>>) -> PyResult<Self> {
        // the extension is registered first so that its `spatialchunk.*` keys
        // can be set along with datafusion's.
        let mut session_config =
            SessionConfig::new().with_option_extension(SpatialchunkOptions::default());
        for (key, value) in config.unwrap_or_default() {
            session_config
                .options_mut()
                .set(&key, &value)
                .map_err(to_py_err)?;
        }
        let ctx = zarr_session_context_with_config(session_config).map_err(to_py_err)?;
        Ok(Self { ctx })
    }

    /// Plan a SQL query, see [SQL](sql.md) for what's supported.
    ///
    /// The query only runs when the results of the returned DataFrame are
    /// requested. Statements like `CREATE EXTERNAL TABLE`, `DROP TABLE` or
    /// `SET` run right away.
    ///
    /// Args:
    ///     query: the SQL query.
    ///
    /// Returns:
    ///     A `DataFrame`.
    fn sql(&self, py: Python<'_>, query: &str) -> PyResult<PyDataFrame> {
        let df = wait_for_future(py, self.ctx.sql(query))?.map_err(to_py_err)?;
        Ok(PyDataFrame::new(df))
    }

    /// Register in-memory Arrow data as a table.
    ///
    /// The data is read entirely when it's registered, and kept in memory.
    ///
    /// Args:
    ///     name: the table name.
    ///     data: any object that implements the Arrow PyCapsule interface
    ///         (`__arrow_c_stream__`), e.g. a `pyarrow.Table` or a polars
    ///         DataFrame.
    // reads the whole stream at registration, since a stream can only be
    // consumed once and the table can be queried any number of times.
    fn register_arrow(&self, name: &str, data: &Bound<'_, PyAny>) -> PyResult<()> {
        let reader = ArrowArrayStreamReader::from_pyarrow_bound(data)?;
        let schema = reader.schema();
        let batches = reader.collect::<Result<Vec<_>, _>>().map_err(to_py_err)?;
        let table = MemTable::try_new(schema, vec![batches]).map_err(to_py_err)?;
        self.ctx
            .register_table(name, Arc::new(table))
            .map_err(to_py_err)?;
        Ok(())
    }

    /// Register a zarr store as a table.
    ///
    /// Only zarr v3 stores are supported. The table has a column per array
    /// directly inside the group the url points at.
    ///
    /// Args:
    ///     name: the table name.
    ///     url: the store location, a local path, `s3://bucket/path` or
    ///         `gs://bucket/path`.
    ///     options: the storage options, see
    ///         [storage options](storage-options.md).
    #[pyo3(signature = (name, url, options=None))]
    fn register_zarr(
        &self,
        py: Python<'_>,
        name: &str,
        url: &str,
        options: Option<HashMap<String, String>>,
    ) -> PyResult<()> {
        let url = ListingTableUrl::parse(url).map_err(to_py_err)?;
        let table_url = ZarrUrlBuilder::try_new(url, options.as_ref())
            .and_then(|builder| builder.build())
            .map_err(to_py_err)?;
        wait_for_future(py, self.ctx.register_zarr(name, table_url))?.map_err(to_py_err)
    }

    /// Register an icechunk repo as a table.
    ///
    /// The table is built like for `register_zarr`, from one version of the
    /// repo. At most one of `branch`, `tag` and `snapshot_id` can be set, the
    /// tip of the `main` branch is read when none is.
    ///
    /// Args:
    ///     name: the table name.
    ///     url: the repo location, a local path, `s3://bucket/path` or
    ///         `gs://bucket/path`.
    ///     branch: read the tip of this branch.
    ///     tag: read the snapshot this tag points at.
    ///     snapshot_id: read this snapshot.
    ///     group: the group inside the repo to build the table from, instead
    ///         of the root group.
    ///     options: the storage options, see
    ///         [storage options](storage-options.md).
    #[allow(clippy::too_many_arguments)]
    #[pyo3(signature = (name, url, branch=None, tag=None, snapshot_id=None, group=None, options=None))]
    fn register_icechunk(
        &self,
        py: Python<'_>,
        name: &str,
        url: &str,
        branch: Option<String>,
        tag: Option<String>,
        snapshot_id: Option<String>,
        group: Option<String>,
        options: Option<HashMap<String, String>>,
    ) -> PyResult<()> {
        let url = ListingTableUrl::parse(url).map_err(to_py_err)?;
        let mut builder = IcechunkUrlBuilder::try_new(url, options.as_ref()).map_err(to_py_err)?;
        let versions = [
            branch.map(IcechunkVersion::BranchTip),
            tag.map(IcechunkVersion::RefTag),
            snapshot_id.map(IcechunkVersion::SnapshotId),
        ];
        for version in versions.into_iter().flatten() {
            builder = builder.with_icechunk_version(version).map_err(to_py_err)?;
        }
        if let Some(group) = group {
            builder = builder.with_icechunk_group(group).map_err(to_py_err)?;
        }
        let table_url = builder.build().map_err(to_py_err)?;
        wait_for_future(py, self.ctx.register_zarr(name, table_url))?.map_err(to_py_err)
    }

    /// Register geoparquet files as a table.
    ///
    /// Geometry columns are recognized from the geoparquet metadata, so they
    /// can be used in the spatial functions directly. Plain parquet files are
    /// read as well.
    ///
    /// Args:
    ///     name: the table name.
    ///     path: a file or a directory of files, a local path,
    ///         `s3://bucket/path` or `gs://bucket/path`.
    ///     options: the storage options, see
    ///         [storage options](storage-options.md).
    #[pyo3(signature = (name, path, options=None))]
    fn register_geoparquet(
        &self,
        py: Python<'_>,
        name: &str,
        path: &str,
        options: Option<HashMap<String, String>>,
    ) -> PyResult<()> {
        wait_for_future(
            py,
            self.ctx.register_geoparquet(name, path, options.as_ref()),
        )?
        .map_err(to_py_err)
    }
}
