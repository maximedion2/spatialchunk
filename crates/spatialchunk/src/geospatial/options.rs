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

use datafusion::common::config::ConfigExtension;
use datafusion::common::extensions_options;

extensions_options! {
    /// The session options of spatialchunk, set with the `spatialchunk.` prefix,
    /// e.g. `SET spatialchunk.prefer_spatial_join = true`.
    pub struct SpatialchunkOptions {
        /// Plan a join with both an equality condition and a spatial predicate
        /// as a spatial join, rather than a hash join on the equality.
        pub prefer_spatial_join: bool, default = false
    }
}

impl ConfigExtension for SpatialchunkOptions {
    const PREFIX: &'static str = "spatialchunk";
}

#[cfg(test)]
mod options_tests {
    use datafusion::prelude::{SessionConfig, SessionContext};

    use super::*;

    fn context() -> SessionContext {
        SessionContext::new_with_config(
            SessionConfig::new().with_option_extension(SpatialchunkOptions::default()),
        )
    }

    fn prefer_spatial_join(ctx: &SessionContext) -> bool {
        ctx.state()
            .config_options()
            .extensions
            .get::<SpatialchunkOptions>()
            .unwrap()
            .prefer_spatial_join
    }

    #[tokio::test]
    async fn test_prefer_spatial_join_default() {
        assert!(!prefer_spatial_join(&context()));
    }

    #[tokio::test]
    async fn test_set_prefer_spatial_join() {
        let ctx = context();
        ctx.sql("SET spatialchunk.prefer_spatial_join = true")
            .await
            .unwrap();
        assert!(prefer_spatial_join(&ctx));
    }

    #[tokio::test]
    async fn test_set_invalid_prefer_spatial_join() {
        let res = context()
            .sql("SET spatialchunk.prefer_spatial_join = maybe")
            .await;
        assert!(res.is_err());
    }
}
