-- Adds the public sharing flag to a database created from an earlier schema.sql.
-- Run once on the existing log database, before deploying the Worker that writes it.
-- New databases created from the current schema.sql already have these and must not run it.
alter table uploads add column public_sharing integer;  -- 1 yes, 0 no, null absent

create table if not exists consents (
  id integer primary key,
  collection_id text not null,
  public_sharing integer not null,  -- 1 yes, 0 no
  recorded_at integer not null,     -- ms since epoch
  client text,
  client_version text
);

create index if not exists consents_collection_recorded on consents (collection_id, recorded_at);
