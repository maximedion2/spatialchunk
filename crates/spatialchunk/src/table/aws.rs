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

use std::fmt;
use std::sync::Arc;
use std::time::{Duration, SystemTime};

use async_trait::async_trait;
use aws_config::default_provider::{credentials, region};
use aws_config::meta::region::ProvideRegion;
use aws_credential_types::provider::{ProvideCredentials, SharedCredentialsProvider};
use tokio::sync::Mutex;
use zarrs_object_store::object_store::aws::{AmazonS3Builder, AmazonS3ConfigKey, AwsCredential};
use zarrs_object_store::object_store::{
    CredentialProvider, Error as ObjectStoreError, Result as ObjectStoreResult,
};

// Credentials are refreshed this long before they expire.
const EXPIRY_MARGIN: Duration = Duration::from_secs(300);

// object_store only reads the region and credentials from env vars, not from
// aws profiles (~/.aws/config, ~/.aws/credentials, sso, ...). Fills in the ones
// that weren't set explicitly, or from env vars, from the aws sdk's default
// chains, so they're resolved like the aws cli does.
pub(crate) async fn with_aws_defaults(mut builder: AmazonS3Builder) -> AmazonS3Builder {
    if builder
        .get_config_value(&AmazonS3ConfigKey::Region)
        .is_none()
    {
        if let Some(region) = region::default_provider().region().await {
            builder = builder.with_region(region.to_string());
        }
    }

    let anonymous = builder
        .get_config_value(&AmazonS3ConfigKey::SkipSignature)
        .as_deref()
        == Some("true");
    if !anonymous
        && builder
            .get_config_value(&AmazonS3ConfigKey::AccessKeyId)
            .is_none()
    {
        let provider = SharedCredentialsProvider::new(credentials::default_provider().await);
        builder = builder.with_credentials(Arc::new(AwsSdkCredentials {
            provider,
            cached: Mutex::new(None),
        }));
    }
    builder
}

// The aws sdk's providers don't cache, so the credentials are kept until
// they're about to expire.
struct AwsSdkCredentials {
    provider: SharedCredentialsProvider,
    cached: Mutex<Option<(Arc<AwsCredential>, Option<SystemTime>)>>,
}

impl fmt::Debug for AwsSdkCredentials {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        f.debug_struct("AwsSdkCredentials").finish_non_exhaustive()
    }
}

#[async_trait]
impl CredentialProvider for AwsSdkCredentials {
    type Credential = AwsCredential;

    async fn get_credential(&self) -> ObjectStoreResult<Arc<AwsCredential>> {
        let mut cached = self.cached.lock().await;
        if let Some((credential, expiry)) = cached.as_ref() {
            if expiry.is_none_or(|expiry| expiry > SystemTime::now() + EXPIRY_MARGIN) {
                return Ok(Arc::clone(credential));
            }
        }

        let credentials =
            self.provider
                .provide_credentials()
                .await
                .map_err(|e| ObjectStoreError::Generic {
                    store: "S3",
                    source: Box::new(e),
                })?;
        let credential = Arc::new(AwsCredential {
            key_id: credentials.access_key_id().to_string(),
            secret_key: credentials.secret_access_key().to_string(),
            token: credentials.session_token().map(str::to_string),
        });
        *cached = Some((Arc::clone(&credential), credentials.expiry()));
        Ok(credential)
    }
}
