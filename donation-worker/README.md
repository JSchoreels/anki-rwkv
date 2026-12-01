# Anki-RWKV campaign uploads

GitHub Pages serves the public campaign and its totals. This Worker issues a 15-minute Dropbox upload link for a new collection snapshot under `/Anki Data`. For archives up to 150 MB, Anki posts the archive directly to Dropbox. The Worker accepts an empty POST at `/v1/upload-link` and returns JSON with a `link` field on success. Anki checks Dropbox’s receipt before scheduling the next donation.

Current clients send a campaign-specific UUIDv4 in the `X-Collection-ID` header when requesting a link or starting a session. Anki generates the ID on the first donation and stores it in synced collection settings. Once it syncs, donations from other devices share the same ID. Two devices donating before the first ID syncs can initially have different IDs. Files are named `anki-<collection-id>-<UTC-timestamp>.colpkg`, using the upload service’s clock. Dropbox adds a numbered suffix on a collision so both snapshots are kept. Older clients can omit the header and continue to receive a fresh random filename.

For larger archives Anki starts a Dropbox upload session with an empty POST to `/v1/upload-session` and the byte count in `X-Upload-Size`. It sends sequential 8 MiB chunks to `/v1/upload-chunk` with the signed session cursor as a bearer token. The Worker streams each chunk to Dropbox. The cursor binds the destination, offset, size and expiration. A client may resend a chunk with the same cursor after a network error. If Dropbox already holds that chunk, it answers with the offset just past it, and the Worker returns the next cursor as if the first attempt had succeeded. Only the final chunk commits the file, and the Worker returns the Dropbox content hash after checking the committed size. Incomplete Dropbox sessions expire after seven days.

## Client keys

Link and session requests may carry two optional headers. `X-Campaign-Client` names the client build with a key from the `CLIENT_KEYS` registry. `X-Campaign-Client-Version` is a free-form version string that is only logged; the Worker keeps it when it is 1–64 printable ASCII characters and logs nothing otherwise. Chunk requests ignore both headers, since the signed cursor already authorizes them.

Client keys are not secrets: they ship in open-source clients and only label where an upload came from. A request without `X-Campaign-Client` is accepted and logged as `legacy`, so older clients keep working. A key that is not in the registry, including an empty value, is refused with 403 `Unknown client key`. A revoked key is refused with 403 `This client can no longer upload`. A key with a `daily_limit` of N is refused with 429 once the log holds N uploads for that client name in the last 24 hours.

`CLIENT_KEYS` is a JSON object stored as a Worker secret, for example `{"<key>": {"client": "anki-desktop"}, "<other key>": {"client": "old-build", "revoked": true}, "<third key>": {"client": "mobile", "daily_limit": 500}}`. Each entry needs a non-empty `client` name; `revoked` and `daily_limit` are optional. A missing secret is an empty registry, in which only clients without a key can upload. Invalid JSON or a malformed entry disables all uploads with 503 until it is fixed. To revoke a client or change its limit, edit the JSON and run `wrangler secret put CLIENT_KEYS` again, which deploys the new value at once.

## Upload log

Every accepted link or session request adds one row to the `uploads` table in the D1 database `anki-rwkv-donations-log` before the Worker calls Dropbox. If the row cannot be written, the Worker issues no link or session and answers 502. Each row holds the time, the route, the client name and version, the first 200 characters of the User-Agent, the donor's collection ID, the requested Dropbox path, the declared size for sessions, and the country, network number (ASN) and network name that Cloudflare reports for the request. The raw IP address is never stored: the row keeps only a keyed hash of it (HMAC-SHA256 with the `LOG_HASH_KEY` secret, 32 hex characters), which can match uploads from the same address without revealing it. Each insert also deletes rows older than 90 days. The table definition is in `schema.sql`.

When the final chunk of a session commits, the Worker records the Dropbox content hash and completion time on the row with the same destination. This update is best effort: if it fails, the donor still gets the receipt. Uploads of 150 MB or less go straight from Anki to Dropbox, so their rows never get a content hash. Dropbox may rename a file on a collision, so the logged destination is the requested path, not necessarily the final file name.

Example queries, run with `wrangler d1 execute anki-rwkv-donations-log --remote --command "..."`:

- uploads per client in the last 7 days: `select client, count(*) from uploads where created_at > (unixepoch() - 7 * 86400) * 1000 group by client`;
- everything logged for one file: `select * from uploads where destination = '/Anki Data/anki-<collection-id>-<timestamp>.colpkg'`.

## Setup and deployment

Run `node --test worker.test.mjs` to check the routes. Deploy this directory with Wrangler 4.36 or later. The configuration binds the per-location rate limiter used for link and session requests and the D1 upload log.

1. Create the log database with `wrangler d1 create anki-rwkv-donations-log` and put the printed ID in `database_id` in `wrangler.toml`.
2. Create the table with `wrangler d1 execute anki-rwkv-donations-log --remote --file=schema.sql`.
3. Set the IP hash key with `wrangler secret put LOG_HASH_KEY`, using a long random value. Changing it later makes old and new hashes incomparable.
4. Set the client registry with `wrangler secret put CLIENT_KEYS`.
5. Deploy with `wrangler deploy`.

The Worker answers 503 to every route while `UPLOAD_LOG` or `LOG_HASH_KEY` is missing.

Register a scoped Dropbox app with Full Dropbox access to reach the existing root folder. Enable file-content write and authorize the campaign owner with PKCE and offline access. Set `DROPBOX_APP_KEY` and `DROPBOX_REFRESH_TOKEN` in the Worker’s encrypted secrets. The refresh token must come from a PKCE grant for this app. Removing the refresh token disables new upload links. Keep the refresh token out of the repository, Pages and the Anki client.
