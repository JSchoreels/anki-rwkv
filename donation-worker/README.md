# Anki-RWKV campaign uploads

GitHub Pages serves the public campaign and its totals. This Worker issues a 15-minute Dropbox upload link for a new collection snapshot under `/Anki Data`. For archives up to 150 MB, Anki posts the archive directly to Dropbox. The Worker accepts an empty POST at `/v1/upload-link` and returns JSON with a `link` field on success. Anki checks Dropbox’s receipt before scheduling the next donation.

Current clients send a campaign-specific UUIDv4 in the `X-Collection-ID` header when requesting a link or starting a session. Anki generates the ID on the first donation and stores it in synced collection settings. Once it syncs, donations from other devices share the same ID. Two devices donating before the first ID syncs can initially have different IDs. Files are named `anki-<collection-id>-<UTC-timestamp>.<format>`, using the upload service’s clock, where `<format>` is `colpkg` or `revlog` (see File format below). Dropbox adds a numbered suffix on a collision so both snapshots are kept. Older clients can omit the header and continue to receive a fresh random filename (`anki-<random-uuid>.<format>`).

For larger archives Anki starts a Dropbox upload session with an empty POST to `/v1/upload-session` and the byte count in `X-Upload-Size`. It sends sequential 8 MiB chunks to `/v1/upload-chunk` with the signed session cursor as a bearer token. The Worker streams each chunk to Dropbox. The cursor binds the destination, offset, size and expiration. A client may resend a chunk with the same cursor after a network error. If Dropbox already holds that chunk, it answers with the offset just past it, and the Worker returns the next cursor as if the first attempt had succeeded. Only the final chunk commits the file, and the Worker returns the Dropbox content hash after checking the committed size. Incomplete Dropbox sessions expire after seven days.

## Client labels

Link and session requests may carry two optional, free-form headers for tracing: `X-Campaign-Client` names the client build and `X-Campaign-Client-Version` its version. They are not checked against any list and never cause a request to be refused. The Worker logs each value when it is 1–64 printable ASCII characters and logs null otherwise, including when the header is absent. Chunk requests ignore both headers, since the signed cursor already authorizes them.

## File format

Link and session requests may carry `X-Campaign-Format: colpkg` (a collection package, the default) or `X-Campaign-Format: revlog` (Anki's research dataset export, protobuf `anki.stats.Dataset`, no text). The value becomes the file extension, for both the named and the random-name case. A missing header means `colpkg`, which is what the Anki-RWKV build and older clients send. Like the public sharing flag, the value must be exact: any other value, including another letter case or an empty value, is refused with HTTP 400 `{"error":"Invalid file format"}` before the Worker logs anything or calls Dropbox. Chunk requests ignore the header, since the signed cursor already fixes the destination path. The logged `destination` records the extension, so the log needs no extra column.

## Public sharing consent

Link and session requests may carry `X-Campaign-Public-Sharing: yes` or `X-Campaign-Public-Sharing: no`, the donor's answer to whether their uploaded data may be published by the campaign as an open dataset. Unlike the client labels, the value must be exact: any other value, including another letter case or an empty value, is refused with HTTP 400 `{"error":"Invalid public sharing flag"}` before the Worker logs anything or calls Dropbox. A missing header comes from a client that predates the question and counts as no consent. Chunk requests ignore the header. The flag does not change the Dropbox path or file name.

Link and session requests may also carry `X-Campaign-Consent-Text`, the version id of the consent wording the donor saw: `dx-consent-v1` (the Anki-RWKV build's first checkbox), `dx-consent-v2` (the FSRS Helper add-on's MIT notice) and `dx-consent-v3` (the opt-in checkbox both clients show since 2026-12-02) so far. The value must be 1–32 characters among letters, digits, `.`, `_` and `-`; any other value, including an empty one, is refused with HTTP 400 `{"error":"Invalid consent text version"}` before the Worker logs anything or calls Dropbox. A missing header comes from an older client and is logged as null. Chunk requests ignore it.

## Upload log

Every accepted link or session request adds one row to the `uploads` table in the D1 database `anki-rwkv-donations-log` before the Worker calls Dropbox. If the row cannot be written, the Worker issues no link or session and answers 502. Each row holds the time, the route, the client name and version, the first 200 characters of the User-Agent, the donor's collection ID, the requested Dropbox path, the declared size for sessions, and the country, network number (ASN) and network name that Cloudflare reports for the request. The raw IP address is never stored: the row keeps only a keyed hash of it (HMAC-SHA256 with the `LOG_HASH_KEY` secret, 32 hex characters), which can match uploads from the same address without revealing it. The row also records the public sharing answer sent with the request (`public_sharing`: 1 yes, 0 no, null when the header is absent) and the consent text version (`text_version`, null when the header is absent). Each insert also deletes rows older than 90 days. The table definitions are in `schema.sql`.

Because `uploads` is pruned, the durable record of consent is the `consents` table, which is append-only and never pruned. Every link or session request that carries both a collection ID and a public sharing answer adds one row: collection ID, answer, time, client name and version, consent text version, and `destination`, the requested Dropbox path of that request's file. Each file therefore keeps its own answer after its `uploads` row is pruned. A request without the public sharing header (for example FSRS Helper 26.11.30, whose text said donated files stay private) adds no row, so its file is never covered. A text version sent without a public sharing answer adds no row either. A request without a collection ID cannot be linked to a donor, so its answer is kept only on its `uploads` row. The `consents` row is written in the same batch as the `uploads` row: if either fails, the Worker issues no link or session and answers 502. Rows recorded before migration 0003 got their `destination` from the matching `uploads` row when it was still there; older ones keep a null `destination`, cover no file, and a `no` among them still withdraws.

Release policy (decision D-1202-02): consent is per upload. A file is releasable only when all of these hold:

- its own link or session request said `yes` with a text version in `dx-consent-v1`, `dx-consent-v2` or `dx-consent-v3` (the list `RELEASABLE_TEXT_VERSIONS` in `scripts/dx_export.py`);
- no `no` for the same collection ID was recorded at or after that `yes`. A `no` withdraws every file uploaded before it, for good; a `yes` after the `no` makes only the later uploads releasable. Example: yes (file A), no (file B), yes (file C) releases only C;
- the local withdrawal ledger of `scripts/dx_export.py` does not withdraw it.

Files uploaded with no header, with `no`, or with `yes` under another or no text version are never releasable, whatever a later answer from either client says. A file that Dropbox renamed on a collision no longer has the requested name, so it is not releasable either. `scripts/dx_export.py` applies this rule (see `docs/DATA_EXPORT.md`). Copies that others already downloaded from an earlier release are outside the campaign's control, and earlier processing stays lawful.

When the final chunk of a session commits, the Worker records the Dropbox content hash and completion time on the row with the same destination. This update is best effort: if it fails, the donor still gets the receipt. Uploads of 150 MB or less go straight from Anki to Dropbox, so their rows never get a content hash. Dropbox may rename a file on a collision, so the logged destination is the requested path, not necessarily the final file name.

Example queries, run with `wrangler d1 execute anki-rwkv-donations-log --remote --command "..."`:

- uploads per client in the last 7 days: `select client, count(*) from uploads where created_at > (unixepoch() - 7 * 86400) * 1000 group by client`;
- everything logged for one file: `select * from uploads where destination = '/Anki Data/anki-<collection-id>-<timestamp>.colpkg'` (or `.revlog`);
- latest consent per collection (what the donor answered last, not what is releasable): `select collection_id, public_sharing, text_version, recorded_at from consents c where id = (select id from consents where collection_id = c.collection_id order by recorded_at desc, id desc limit 1)`;
- the answer recorded for each file: `select destination, public_sharing, text_version, recorded_at, client, client_version from consents where collection_id = '<collection-id>' order by recorded_at`;
- releasable files, the same rule as `scripts/dx_export.py` apart from its local ledger and its file name check: `select c.destination, c.text_version from consents c where c.public_sharing = 1 and c.text_version in ('dx-consent-v1', 'dx-consent-v2', 'dx-consent-v3') and c.destination is not null and not exists (select 1 from consents n where n.collection_id = c.collection_id and n.public_sharing = 0 and n.recorded_at >= c.recorded_at) order by c.recorded_at`. A logged request does not prove the upload finished, so check each file exists in Dropbox.

To export the consents for `scripts/dx_export.py --consents`, write the JSON to a file outside the repository (the default path is `%LOCALAPPDATA%/anki-rwkv-donations/consents.json`, or `~/anki-rwkv-donations/consents.json` without `LOCALAPPDATA`): `cd ~/workspace/anki-rwkv/donation-worker && nvm use 22.22.3 && npx wrangler@4 d1 execute anki-rwkv-donations-log --remote --json --command "select collection_id, public_sharing, recorded_at, text_version, destination from consents" > ~/anki-rwkv-donations/consents.json`.

## Setup and deployment

Run `node --test worker.test.mjs` to check the routes. Deploy this directory with Wrangler 4.36 or later. The configuration binds the per-location rate limiter used for link and session requests and the D1 upload log.

1. Create the log database with `wrangler d1 create anki-rwkv-donations-log` and put the printed ID in `database_id` in `wrangler.toml`.
2. Create the tables with `wrangler d1 execute anki-rwkv-donations-log --remote --file=schema.sql`. A new database created from the current `schema.sql` needs no migration. An existing database instead runs, once each and in order, only the migrations it has not run yet, before deploying a Worker that writes their columns (until then every link and session request fails with 502):
   - a database created before public sharing (no `public_sharing` column, no `consents` table) runs `migrations/0001_public_sharing.sql`, then `migrations/0002_consent_text_version.sql`, then `migrations/0003_consent_destination.sql`;
   - a database that already ran 0001 but not 0002 runs 0002, then 0003;
   - the production `anki-rwkv-donations-log`, which already ran 0001 and 0002, runs only 0003: `cd ~/workspace/anki-rwkv/donation-worker && nvm use 22.22.3 && npx wrangler@4 d1 execute anki-rwkv-donations-log --remote --file=migrations/0003_consent_destination.sql`. Run it soon, before deploying this Worker: its backfill recovers each existing `consents` row's file, and the answers the old Worker skipped as repeats, only from the `uploads` rows of the last 90 days.

   Running a migration twice, or on a database created from the current `schema.sql`, fails on a duplicate column; it never removes data.
3. Set the IP hash key with `wrangler secret put LOG_HASH_KEY`, using a long random value. Changing it later makes old and new hashes incomparable.
4. Deploy with `wrangler deploy`.

The Worker answers 503 to every route while `UPLOAD_LOG` or `LOG_HASH_KEY` is missing.

Register a scoped Dropbox app with Full Dropbox access to reach the existing root folder. Enable file-content write and authorize the campaign owner with PKCE and offline access. Set `DROPBOX_APP_KEY` and `DROPBOX_REFRESH_TOKEN` in the Worker’s encrypted secrets. The refresh token must come from a PKCE grant for this app. Removing the refresh token disables new upload links. Keep the refresh token out of the repository, Pages and the Anki client.
