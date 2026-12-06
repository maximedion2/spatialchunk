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

use async_trait::async_trait;
use datafusion::datasource::file_format::FileFormatFactory;
use datafusion::datasource::listing::{
    ListingOptions, ListingTable, ListingTableConfig, ListingTableUrl,
};
use datafusion::error::Result as DfResult;
use datafusion::prelude::SessionContext;

use super::file_source::geoparquet_file_source::GeoParquetFormatFactory;
use crate::table::ZarrUrlBuilder;

// Extension trait to register a geoparquet table on a [`SessionContext`].
//
// datafusion's `register_parquet` hardcodes the vanilla parquet format, so it
// would bypass the geoparquet reader even on a session where it replaced the
// vanilla format. The options take the same `s3.*` / `gcs.*` keys as zarr
// stores, and a remote url registers an object store for its bucket on the
// session, replacing any previous one for that bucket.
#[async_trait]
pub trait RegisterGeoParquet {
    async fn register_geoparquet(
        &self,
        name: &str,
        path: &str,
        options: Option<&HashMap<String, String>>,
    ) -> DfResult<()>;
}

#[async_trait]
impl RegisterGeoParquet for SessionContext {
    async fn register_geoparquet(
        &self,
        name: &str,
        path: &str,
        options: Option<&HashMap<String, String>>,
    ) -> DfResult<()> {
        let table_url = ListingTableUrl::parse(path)?;
        if let Some(store) = ZarrUrlBuilder::try_new(table_url.clone(), options)?
            .build_object_store()
            .await?
        {
            self.register_object_store(table_url.object_store().as_ref(), store);
        }

        let state = self.state();
        let format =
            <GeoParquetFormatFactory as Default>::default().create(&state, &HashMap::new())?;
        let listing_options = ListingOptions::new(format)
            .with_file_extension(".parquet")
            .with_session_config_options(state.config());
        let config = ListingTableConfig::new(table_url)
            .with_listing_options(listing_options)
            .infer_schema(&state)
            .await?;
        self.register_table(name, Arc::new(ListingTable::try_new(config)?))?;
        Ok(())
    }
}
