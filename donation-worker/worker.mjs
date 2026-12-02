const api = "https://api.dropboxapi.com";
const content = "https://content.dropboxapi.com/2/files/upload_session/";
const chunkBytes = 8 * 1024 * 1024;
const maxSessionBytes = 2 ** 41 - 2 ** 22;
const retentionDays = 90;
const dayMs = 86400000;
const logAttempts = 5;
const encoder = new TextEncoder();
let cachedToken;

function reply(status, payload) {
  return Response.json(payload, { status, headers: { "Cache-Control": "no-store" } });
}

// `now` is also the logged created_at and recorded_at, so a file's name, its
// upload row and its consent row all carry the same time.
// `format` is the file extension: "colpkg" (a collection package) or "revlog"
// (Anki's research dataset export).
function destination(collectionId, now, format) {
  const timestamp = new Date(now).toISOString().replaceAll(":", "-");
  const name = collectionId ? `${collectionId}-${timestamp}` : crypto.randomUUID();
  return { path: `/Anki Data/anki-${name}.${format}`, mode: "add", strict_conflict: true, autorename: true };
}

async function accessToken(env) {
  if (cachedToken && cachedToken.expires > Date.now()) return cachedToken.value;
  const response = await fetch(api + "/oauth2/token", {
    method: "POST", redirect: "manual",
    body: new URLSearchParams({
      grant_type: "refresh_token", client_id: env.DROPBOX_APP_KEY,
      refresh_token: env.DROPBOX_REFRESH_TOKEN,
    }),
  });
  if (!response.ok) throw new Error("Dropbox authorization failed");
  const { access_token, expires_in } = await response.json();
  if (typeof access_token !== "string" || !access_token) throw new Error("Invalid Dropbox token");
  cachedToken = { value: access_token, expires: Date.now() + (expires_in - 60) * 1000 };
  return access_token;
}

async function dropbox(env, url, headers, body, allowConflict = false) {
  const token = await accessToken(env);
  const response = await fetch(url, {
    method: "POST", redirect: "manual",
    headers: { ...headers, Authorization: "Bearer " + token }, body,
  });
  if (response.status === 401) cachedToken = undefined;
  if (!response.ok && !(allowConflict && response.status === 409)) {
    throw new Error("Dropbox request failed: " + response.status);
  }
  return response;
}

function sessionCall(env, method, args, body, allowConflict) {
  return dropbox(env, content + method, {
    "Content-Type": "application/octet-stream", "Dropbox-API-Arg": JSON.stringify(args),
  }, body, allowConflict);
}

// Only a cursor issued by this Worker can append or commit. The signature binds
// the Dropbox session, destination, declared size, offset and expiry together.
function signingKey(env) {
  return crypto.subtle.importKey("raw", encoder.encode("anki-session-v1:" + env.DROPBOX_REFRESH_TOKEN),
    { name: "HMAC", hash: "SHA-256" }, false, ["sign", "verify"]);
}

async function nextChunk(env, state) {
  const payload = btoa(JSON.stringify(state));
  const signature = await crypto.subtle.sign("HMAC", await signingKey(env), encoder.encode(payload));
  const token = payload + "." + btoa(String.fromCharCode(...new Uint8Array(signature)));
  return reply(200, { session: token, offset: state.offset, chunk_size: chunkBytes });
}

async function readCursor(env, request) {
  const header = request.headers.get("Authorization") || "";
  if (!header.startsWith("Bearer ") || header.length > 4096) return null;
  const parts = header.slice(7).split(".");
  if (parts.length !== 2) return null;
  try {
    const signature = Uint8Array.from(atob(parts[1]), c => c.charCodeAt(0));
    if (!await crypto.subtle.verify("HMAC", await signingKey(env), signature, encoder.encode(parts[0]))) return null;
    const state = JSON.parse(atob(parts[0]));
    return state.expires > Date.now() ? state : null;
  } catch {
    return null;
  }
}

// Optional free-form labels for tracing: kept only when short printable ASCII.
function label(request, name) {
  const value = request.headers.get(name);
  return value !== null && /^[\x20-\x7e]{1,64}$/.test(value) ? value : null;
}

async function ipHash(env, ip) {
  if (!ip) return null;
  const key = await crypto.subtle.importKey("raw", encoder.encode("anki-ip-v1:" + env.LOG_HASH_KEY),
    { name: "HMAC", hash: "SHA-256" }, false, ["sign"]);
  const digest = new Uint8Array(await crypto.subtle.sign("HMAC", key, encoder.encode(ip)));
  return Array.from(digest, b => b.toString(16).padStart(2, "0")).join("").slice(0, 32);
}

// Records an allowed link or session request before Dropbox is called, and
// prunes rows past the retention window. A failure here must stop the upload.
// A public sharing answer tied to a collection ID also goes to `consents`,
// which is append-only and never pruned: one row per answered request, with
// the requested Dropbox path, so each file keeps its own answer and consent
// text version after its upload row is pruned.
async function logUpload(env, request, fields) {
  const cf = request.cf || {};
  const now = fields.now;
  const db = env.UPLOAD_LOG;
  const client = label(request, "X-Campaign-Client");
  const clientVersion = label(request, "X-Campaign-Client-Version");
  const statements = [
    db.prepare(`insert into uploads (created_at, route, client, client_version, user_agent, collection_id,
      destination, size, country, asn, as_org, ip_hash, public_sharing, text_version)
      values (?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?)`).bind(
      now, fields.route, client, clientVersion,
      request.headers.get("User-Agent")?.slice(0, 200) ?? null,
      fields.collectionId, fields.destination, fields.size ?? null,
      typeof cf.country === "string" ? cf.country : null,
      Number.isSafeInteger(cf.asn) ? cf.asn : null,
      typeof cf.asOrganization === "string" ? cf.asOrganization.slice(0, 100) : null,
      await ipHash(env, request.headers.get("CF-Connecting-IP")),
      fields.publicSharing, fields.textVersion,
    ),
    db.prepare("delete from uploads where created_at < ?").bind(now - retentionDays * dayMs),
  ];
  if (fields.collectionId !== null && fields.publicSharing !== null) {
    statements.push(db.prepare(`insert into consents (collection_id, public_sharing, recorded_at, client,
      client_version, text_version, destination) values (?, ?, ?, ?, ?, ?, ?)`).bind(
      fields.collectionId, fields.publicSharing, now, client, clientVersion, fields.textVersion,
      fields.destination,
    ));
  }
  await db.batch(statements);
}

// Logs the request under a destination no other request was given: the unique
// index on uploads.destination refuses a second request in the same
// millisecond for the same collection and format, so the whole batch is
// retried 1 ms later (up to logAttempts in total). Any other failure is not
// retried. Returns the commit info of the logged destination.
async function logUniqueUpload(env, request, fields, format) {
  let now = Date.now();
  for (let attempt = 1; ; attempt++) {
    const commit = destination(fields.collectionId, now, format);
    try {
      await logUpload(env, request, { ...fields, now, destination: commit.path });
      return commit;
    } catch (error) {
      if (attempt >= logAttempts || !/UNIQUE constraint failed: uploads\.destination/.test(String(error?.message))) {
        throw error;
      }
      now = Math.max(Date.now(), now + 1);
    }
  }
}

async function acceptChunk(env, request) {
  const state = await readCursor(env, request);
  if (!state) return reply(403, { error: "Invalid or expired upload session" });
  const length = Math.min(chunkBytes, state.size - state.offset);
  if (!request.body || request.headers.get("Content-Length") !== String(length)) {
    return reply(400, { error: "Unexpected chunk length" });
  }
  const cursor = { session_id: state.id, offset: state.offset };
  const next = state.offset + length;
  if (next === state.size) {
    const response = await sessionCall(env, "finish", { cursor, commit: state.commit }, request.body);
    const metadata = await response.json();
    if (metadata.size !== state.size || !/^[0-9a-f]{64}$/.test(metadata.content_hash)) {
      throw new Error("Invalid Dropbox receipt");
    }
    try {
      await env.UPLOAD_LOG.prepare("update uploads set content_hash = ?, completed_at = ? where destination = ?")
        .bind(metadata.content_hash, Date.now(), state.commit.path).run();
    } catch (error) {
      // The file is committed; a missing log entry must not hide the receipt.
      console.error("Upload log update failed", error.name);
    }
    return reply(200, { "content-hash": metadata.content_hash });
  }
  const appended = await sessionCall(env, "append_v2", { cursor }, request.body, true);
  if (appended.status === 409) {
    // A client retrying after a lost reply resends a chunk Dropbox already
    // holds. Dropbox then reports the offset just past it.
    const { error } = await appended.json();
    if (error?.[".tag"] !== "incorrect_offset" || error.correct_offset !== next) {
      throw new Error("Dropbox request failed: 409");
    }
  }
  return nextChunk(env, { ...state, offset: next });
}

export default {
  async fetch(request, env) {
    const path = new URL(request.url).pathname;
    if (!["/v1/upload-link", "/v1/upload-session", "/v1/upload-chunk"].includes(path)) {
      return reply(404, { error: "Unknown route" });
    }
    if (request.method !== "POST") return new Response(null, { status: 405, headers: { Allow: "POST" } });
    if (!env.DROPBOX_APP_KEY || !env.DROPBOX_REFRESH_TOKEN || !env.UPLOAD_LIMIT
      || !env.UPLOAD_LOG || !env.LOG_HASH_KEY) {
      return reply(503, { error: "Campaign uploads are unavailable" });
    }
    try {
      if (path === "/v1/upload-chunk") return await acceptChunk(env, request);
      if (request.body) {
        for await (const chunk of request.body) {
          if (chunk.byteLength) return reply(400, { error: "Send an empty request" });
        }
      }
      const limit = await env.UPLOAD_LIMIT.limit({ key: request.headers.get("CF-Connecting-IP") || "unknown" });
      if (!limit.success) return reply(429, { error: "Try again later" });
      const collectionId = request.headers.get("X-Collection-ID");
      if (collectionId !== null && !/^[0-9a-f]{8}-[0-9a-f]{4}-4[0-9a-f]{3}-[89ab][0-9a-f]{3}-[0-9a-f]{12}$/.test(collectionId)) {
        return reply(400, { error: "Invalid collection ID" });
      }
      // Consent must be exact: absent means unknown (not consented), anything
      // other than yes or no is refused.
      const sharing = request.headers.get("X-Campaign-Public-Sharing");
      if (sharing !== null && sharing !== "yes" && sharing !== "no") {
        return reply(400, { error: "Invalid public sharing flag" });
      }
      const publicSharing = sharing === null ? null : Number(sharing === "yes");
      // The version id of the consent wording the donor saw; absent for older clients.
      const textVersion = request.headers.get("X-Campaign-Consent-Text");
      if (textVersion !== null && !/^[A-Za-z0-9._-]{1,32}$/.test(textVersion)) {
        return reply(400, { error: "Invalid consent text version" });
      }
      // The uploaded file's format, used as its extension; absent means colpkg.
      const format = request.headers.get("X-Campaign-Format") ?? "colpkg";
      if (format !== "colpkg" && format !== "revlog") {
        return reply(400, { error: "Invalid file format" });
      }
      const entry = { collectionId, publicSharing, textVersion };
      if (path === "/v1/upload-session") {
        const size = Number(request.headers.get("X-Upload-Size"));
        if (!Number.isSafeInteger(size) || size <= 0 || size > maxSessionBytes) {
          return reply(400, { error: "Invalid collection size" });
        }
        const commit = await logUniqueUpload(env, request, { ...entry, route: "session", size }, format);
        const response = await sessionCall(env, "start", {}, new Uint8Array());
        const { session_id } = await response.json();
        if (typeof session_id !== "string" || !session_id) throw new Error("Invalid Dropbox session");
        return await nextChunk(env, { id: session_id, offset: 0, size, commit, expires: Date.now() + 7 * 86400000 });
      }
      const commit = await logUniqueUpload(env, request, { ...entry, route: "link" }, format);
      const response = await dropbox(env, api + "/2/files/get_temporary_upload_link",
        { "Content-Type": "application/json" }, JSON.stringify({ commit_info: commit, duration: 900 }));
      const { link } = await response.json();
      if (typeof link !== "string" || !link.startsWith("https://content.dropboxapi.com/apitul/1/")) {
        throw new Error("Invalid Dropbox upload link");
      }
      return reply(200, { link });
    } catch (error) {
      console.error("Campaign upload failed", path, error.name);
      return reply(502, { error: "Dropbox upload unavailable" });
    }
  },
};
