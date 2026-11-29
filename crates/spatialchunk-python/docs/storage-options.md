# Storage options

`register_zarr`, `register_icechunk` and `register_geoparquet` take an `options`
dict to configure access to remote storage. The keys are namespaced, `s3.*` for
Amazon S3 (and S3 compatible stores) and `gcs.*` for Google Cloud Storage, and
all values are strings, e.g. `"true"` for a boolean.

```python
ctx.register_zarr(
    "era5",
    "s3://bucket/path/to/store",
    options={"s3.region": "us-east-1", "s3.anonymous": "true"},
)
```

The same keys can be used in the `OPTIONS` of a `CREATE EXTERNAL TABLE ... STORED AS
ZARR_STORE` or `STORED AS ICECHUNK_REPO` statement.

Only the options of the backend matching the url's scheme (`s3://` or `gs://`)
can be set, and no options are accepted for local paths.

## S3

| Option | zarr / geoparquet | icechunk | Description |
|---|---|---|---|
| `s3.region` | ✓ | ✓ | The bucket's region, e.g. `us-east-1`. |
| `s3.endpoint` | ✓ | ✓ | A custom endpoint url, for S3 compatible stores (e.g. MinIO). |
| `s3.allow_http` | ✓ | ✓ | Allow non-TLS (`http://`) connections. |
| `s3.force_path_style` | ✓ | ✓ | Use path-style urls (`endpoint/bucket/key`) instead of virtual-hosted-style urls (`bucket.endpoint/key`). |
| `s3.anonymous` | ✓ | ✓ | Don't sign requests, for public buckets. |
| `s3.access_key_id` | ✓ | ✓ | The access key id. |
| `s3.secret_access_key` | ✓ | ✓ | The secret access key. |
| `s3.session_token` | ✓ | ✓ | A session token, for temporary credentials. |
| `s3.requester_pays` | | ✓ | Accept the charges for reading from a requester pays bucket. |
| `s3.checksum_algorithm` | | ✓ | One of `crc32`, `crc32c`, `crc64nvme`, `sha1` or `sha256`. |
| `s3.network_stream_timeout_seconds` | | ✓ | The timeout for network streams, in seconds. |

## GCS

| Option | zarr / geoparquet | icechunk | Description |
|---|---|---|---|
| `gcs.service_account` | ✓ | ✓ | The path to a service account file. |
| `gcs.service_account_key` | ✓ | ✓ | A service account key, as a serialized JSON string. |
| `gcs.application_credentials` | ✓ | ✓ | The path to an application credentials file. |
| `gcs.bearer_token` | | ✓ | A bearer token. |
| `gcs.anonymous` | ✓ | ✓ | Don't sign requests, for public buckets. |
| `gcs.endpoint` | ✓ | | A custom endpoint url. |

## Credentials

A single credential source should be set: either `*.anonymous`, or the credential
options (e.g. `s3.access_key_id` with `s3.secret_access_key`, or one of the
`gcs.*` credential options).

When no credentials are set, they're read from the environment, e.g.
`AWS_ACCESS_KEY_ID` / `AWS_SECRET_ACCESS_KEY` for S3, or
`GOOGLE_APPLICATION_CREDENTIALS` for GCS. For zarr stores and geoparquet files,
the other options are also read from the environment when they're not set (e.g.
`AWS_REGION`). For icechunk repos, only the region is, from `AWS_DEFAULT_REGION`.

## Geoparquet

Geoparquet files are read through a storage connection registered on the session
for the whole bucket. Registering a remote geoparquet table replaces the
connection for its bucket, along with the options it was set up with.
