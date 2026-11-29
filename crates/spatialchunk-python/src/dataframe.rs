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

use std::ffi::CString;

use arrow::array::{RecordBatch, RecordBatchReader};
use arrow::datatypes::SchemaRef;
use arrow::error::ArrowError;
use arrow::ffi_stream::FFI_ArrowArrayStream;
use arrow::pyarrow::ToPyArrow;
use datafusion::dataframe::DataFrame;
use datafusion::physical_plan::SendableRecordBatchStream;
use futures::StreamExt;
use pyo3::prelude::*;
use pyo3::types::PyCapsule;

use crate::utils::{get_tokio_runtime, to_py_err, wait_for_future};

/// The result of a SQL query, a subset of DataFusion's DataFrame.
///
/// A DataFrame is lazy, the query only runs when its results are requested,
/// and runs again on every request. It also implements the Arrow PyCapsule
/// interface, so it can be passed to any library that accepts Arrow data,
/// e.g. `pyarrow.table(df)` or `polars.from_arrow(df)`.
#[pyclass(name = "DataFrame", module = "spatialchunk._internal", frozen)]
pub struct PyDataFrame {
    df: DataFrame,
}

impl PyDataFrame {
    pub(crate) fn new(df: DataFrame) -> Self {
        Self { df }
    }
}

#[pymethods]
impl PyDataFrame {
    /// The schema of the results, as a `pyarrow.Schema`. Doesn't run the query.
    fn schema<'py>(&self, py: Python<'py>) -> PyResult<Bound<'py, PyAny>> {
        self.df.schema().as_arrow().to_pyarrow(py)
    }

    /// Run the query and return the results as a list of `pyarrow.RecordBatch`.
    fn collect<'py>(&self, py: Python<'py>) -> PyResult<Vec<Bound<'py, PyAny>>> {
        let batches = wait_for_future(py, self.df.clone().collect())?.map_err(to_py_err)?;
        batches.iter().map(|b| b.to_pyarrow(py)).collect()
    }

    /// Run the query and return the results as a `pyarrow.Table`.
    fn to_arrow_table<'py>(&self, py: Python<'py>) -> PyResult<Bound<'py, PyAny>> {
        let batches = self.collect(py)?;
        let schema = self.schema(py)?;
        py.import("pyarrow")?
            .getattr("Table")?
            .call_method1("from_batches", (batches, schema))
    }

    /// Run the query and return the results as a `pandas.DataFrame`. Requires
    /// pandas.
    fn to_pandas<'py>(&self, py: Python<'py>) -> PyResult<Bound<'py, PyAny>> {
        self.to_arrow_table(py)?.call_method0("to_pandas")
    }

    /// Run the query and return the number of rows in the results.
    fn count(&self, py: Python<'_>) -> PyResult<usize> {
        wait_for_future(py, self.df.clone().count())?.map_err(to_py_err)
    }

    /// Run the query and print the first `num` rows of the results.
    // printed through python rather than rust's stdout, so that it shows up
    // in notebooks.
    #[pyo3(signature = (num=20))]
    fn show(&self, py: Python<'_>, num: usize) -> PyResult<()> {
        let df = self.df.clone().limit(0, Some(num)).map_err(to_py_err)?;
        let table = wait_for_future(py, df.to_string())?.map_err(to_py_err)?;
        py_print(py, table)
    }

    /// Print the query plan.
    ///
    /// Args:
    ///     verbose: also print the plan at each step of the optimization.
    ///     analyze: run the query, and print the plan with the metrics
    ///         collected while running it.
    #[pyo3(signature = (verbose=false, analyze=false))]
    fn explain(&self, py: Python<'_>, verbose: bool, analyze: bool) -> PyResult<()> {
        let df = self
            .df
            .clone()
            .explain(verbose, analyze)
            .map_err(to_py_err)?;
        let plan = wait_for_future(py, df.to_string())?.map_err(to_py_err)?;
        py_print(py, plan)
    }

    /// Run the query and stream the results through the Arrow PyCapsule
    /// interface, one batch at a time. The requested schema is ignored.
    // the requested schema is optional to honor in the pycapsule interface,
    // the stream is always produced with the dataframe's schema.
    #[allow(unused_variables)]
    #[pyo3(signature = (requested_schema=None))]
    fn __arrow_c_stream__<'py>(
        &self,
        py: Python<'py>,
        requested_schema: Option<Bound<'py, PyAny>>,
    ) -> PyResult<Bound<'py, PyCapsule>> {
        let stream = wait_for_future(py, self.df.clone().execute_stream())?.map_err(to_py_err)?;
        let reader = StreamReader {
            schema: stream.schema(),
            stream,
        };
        let ffi_stream = FFI_ArrowArrayStream::new(Box::new(reader));
        let name = CString::new("arrow_array_stream").expect("valid capsule name");
        PyCapsule::new(py, ffi_stream, Some(name))
    }
}

fn py_print(py: Python<'_>, text: String) -> PyResult<()> {
    py.import("builtins")?.getattr("print")?.call1((text,))?;
    Ok(())
}

// Blocking adapter over the async stream, for consumers of the C stream
// interface, which pull batches synchronously.
struct StreamReader {
    schema: SchemaRef,
    stream: SendableRecordBatchStream,
}

impl Iterator for StreamReader {
    type Item = Result<RecordBatch, ArrowError>;

    fn next(&mut self) -> Option<Self::Item> {
        get_tokio_runtime()
            .block_on(self.stream.next())
            .map(|res| res.map_err(|e| ArrowError::ExternalError(Box::new(e))))
    }
}

impl RecordBatchReader for StreamReader {
    fn schema(&self) -> SchemaRef {
        self.schema.clone()
    }
}
