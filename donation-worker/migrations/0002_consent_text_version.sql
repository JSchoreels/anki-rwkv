-- Adds the consent text version to a database that already ran 0001_public_sharing.sql.
-- Run once, before deploying the Worker that writes it.
-- New databases created from the current schema.sql already have these and must not run it.
alter table uploads add column text_version text;   -- X-Campaign-Consent-Text, null absent
alter table consents add column text_version text;  -- X-Campaign-Consent-Text, null absent
