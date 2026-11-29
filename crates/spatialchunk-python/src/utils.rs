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

use std::future::Future;
use std::sync::OnceLock;
use std::time::Duration;

use pyo3::create_exception;
use pyo3::exceptions::PyException;
use pyo3::prelude::*;
use tokio::runtime::Runtime;

create_exception!(
    spatialchunk,
    SpatialchunkError,
    PyException,
    "Raised when registering a table or running a query fails."
);

pub(crate) fn to_py_err(e: impl std::fmt::Display) -> PyErr {
    SpatialchunkError::new_err(e.to_string())
}

pub(crate) fn get_tokio_runtime() -> &'static Runtime {
    static RUNTIME: OnceLock<Runtime> = OnceLock::new();
    RUNTIME.get_or_init(|| Runtime::new().expect("failed to create the tokio runtime"))
}

// Runs the future without the GIL, waking up periodically to check for python
// signals so that a ctrl-c interrupts long running queries.
pub(crate) fn wait_for_future<F>(py: Python<'_>, fut: F) -> PyResult<F::Output>
where
    F: Future + Send,
    F::Output: Send,
{
    py.detach(|| {
        get_tokio_runtime().block_on(async {
            tokio::pin!(fut);
            loop {
                tokio::select! {
                    res = &mut fut => return Ok(res),
                    _ = tokio::time::sleep(Duration::from_millis(100)) => {
                        Python::attach(|py| py.check_signals())?;
                    }
                }
            }
        })
    })
}
