create table if not exists uploads (
  id integer primary key,
  created_at integer not null,      -- ms since epoch
  route text not null,              -- 'link' or 'session'
  client text,                      -- X-Campaign-Client, null when absent or invalid
  client_version text,
  user_agent text,                  -- first 200 characters
  collection_id text,
  destination text not null,        -- requested Dropbox path
  size integer,                     -- X-Upload-Size for sessions
  country text,                     -- request.cf.country
  asn integer,                      -- request.cf.asn
  as_org text,                      -- request.cf.asOrganization, first 100 characters
  ip_hash text,                     -- HMAC of CF-Connecting-IP, never the raw IP
  content_hash text,                -- set when a chunked upload commits
  completed_at integer,
  public_sharing integer,           -- X-Campaign-Public-Sharing: 1 yes, 0 no, null absent
  text_version text                 -- X-Campaign-Consent-Text, null absent
);

create index if not exists uploads_client_created on uploads (client, created_at);
create index if not exists uploads_created on uploads (created_at);
create index if not exists uploads_destination on uploads (destination);
create index if not exists uploads_ip_hash on uploads (ip_hash);

-- Public sharing answers per collection: append-only and never pruned. A row is
-- added when a request's answer or consent text version differs from the latest
-- row for its collection.
create table if not exists consents (
  id integer primary key,
  collection_id text not null,
  public_sharing integer not null,  -- 1 yes, 0 no
  recorded_at integer not null,     -- ms since epoch
  client text,                      -- X-Campaign-Client, null when absent or invalid
  client_version text,
  text_version text                 -- X-Campaign-Consent-Text, null absent
);

create index if not exists consents_collection_recorded on consents (collection_id, recorded_at);
