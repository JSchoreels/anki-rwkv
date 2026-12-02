-- Makes every upload destination unique on a database that already ran 0003_consent_destination.sql: one request,
-- one Dropbox file, so a consents row identifies exactly one request's file. The Worker retries a same-millisecond
-- clash 1 ms later instead of giving two requests one name.
-- It fails, and changes nothing, if any destination was already given to two requests in the last 90 days (the
-- uploads rows kept): report that and do not deploy. Every consents row so far was recorded within those 90 days
-- (consents started on 2026-12-02), so a success proves no consented destination was ever shared.
-- Run once, before deploying the Worker that relies on it.
-- New databases created from the current schema.sql already have the unique index and must not run it.
create unique index uploads_destination_unique on uploads (destination);
drop index if exists uploads_destination;
