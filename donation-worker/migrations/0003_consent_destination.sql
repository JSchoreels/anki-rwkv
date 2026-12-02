-- Adds the per-upload file to consents on a database that already ran 0002_consent_text_version.sql,
-- and backfills it from the uploads table (pruned after 90 days, so only recent rows can be recovered).
-- Run once, before deploying the Worker that writes it.
-- New databases created from the current schema.sql already have the column and must not run it.
alter table consents add column destination text;  -- requested Dropbox path; null when not recoverable
-- Existing rows: the upload logged in the same request (same collection, same time, same answer).
update consents set destination = (select u.destination from uploads u
  where u.collection_id = consents.collection_id and u.created_at = consents.recorded_at
    and u.public_sharing = consents.public_sharing order by u.id limit 1)
  where destination is null;
-- Answered requests the old deduplication skipped, still in uploads (last 90 days).
insert into consents (collection_id, public_sharing, recorded_at, client, client_version, text_version, destination)
  select collection_id, public_sharing, created_at, client, client_version, text_version, destination from uploads u
  where collection_id is not null and public_sharing is not null
    and not exists (select 1 from consents c where c.destination = u.destination);
create index if not exists consents_destination on consents (destination);
