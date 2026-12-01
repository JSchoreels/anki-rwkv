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
  completed_at integer
);

create index if not exists uploads_client_created on uploads (client, created_at);
create index if not exists uploads_created on uploads (created_at);
create index if not exists uploads_destination on uploads (destination);
create index if not exists uploads_ip_hash on uploads (ip_hash);
