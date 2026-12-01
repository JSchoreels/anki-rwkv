const api = "https://api.dropboxapi.com";
const content = "https://content.dropboxapi.com/2/files/upload_session/";
const chunkBytes = 8 * 1024 * 1024;
const maxSessionBytes = 2 ** 41 - 2 ** 22;
const retentionDays = 90;
const dayMs = 86400000;
const encoder = new TextEncoder();
let cachedToken;
let cachedClients;

function reply(status, payload) {
  return Response.json(payload, { status, headers: { "Cache-Control": "no-store" } });
}

function destination(collectionId) {
  const timestamp = new Date().toISOString().replaceAll(":", "-");
  const name = collectionId ? `${collectionId}-${timestamp}` : crypto.randomUUID();
  return { path: `/Anki Data/anki-${name}.colpkg`, mode: "add", strict_conflict: true, autorename: true };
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

// Client keys are public labels shipped in open-source clients, not secrets.
// The registry only names them and lets the campaign owner revoke or cap one.
function clientRegistry(env) {
  const raw = env.CLIENT_KEYS || "{}";
  if (cachedClients?.raw === raw) return cachedClients.registry;
  let registry;
  try {
    registry = JSON.parse(raw);
  } catch {
    return null;
  }
  if (!registry || typeof registry !== "object" || Array.isArray(registry)) return null;
  for (const entry of Object.values(registry)) {
    if (!entry || typeof entry !== "object" || typeof entry.client !== "string" || !entry.client
      || (entry.daily_limit !== undefined && !(Number.isSafeInteger(entry.daily_limit) && entry.daily_limit >= 0))) {
      return null;
    }
  }
  cachedClients = { raw, registry };
  return registry;
}

// Returns the client name to log, or an error reply.
async function identifyClient(env, request) {
  const registry = clientRegistry(env);
  if (!registry) return reply(503, { error: "Campaign uploads are unavailable" });
  const key = request.headers.get("X-Campaign-Client");
  if (key === null) return "legacy";
  if (!key || !Object.hasOwn(registry, key)) return reply(403, { error: "Unknown client key" });
  const entry = registry[key];
  if (entry.revoked === true) return reply(403, { error: "This client can no longer upload" });
  if (entry.daily_limit !== undefined) {
    const row = await env.UPLOAD_LOG.prepare("select count(*) as n from uploads where client = ? and created_at > ?")
      .bind(entry.client, Date.now() - dayMs).first();
    if ((row?.n ?? 0) >= entry.daily_limit) return reply(429, { error: "Try again later" });
  }
  return entry.client;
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
async function logUpload(env, request, fields) {
  const version = request.headers.get("X-Campaign-Client-Version");
  const cf = request.cf || {};
  const now = Date.now();
  const db = env.UPLOAD_LOG;
  await db.batch([
    db.prepare(`insert into uploads (created_at, route, client, client_version, user_agent, collection_id,
      destination, size, country, asn, as_org, ip_hash) values (?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?)`).bind(
      now, fields.route, fields.client,
      version !== null && /^[\x20-\x7e]{1,64}$/.test(version) ? version : null,
      request.headers.get("User-Agent")?.slice(0, 200) ?? null,
      fields.collectionId, fields.destination, fields.size ?? null,
      typeof cf.country === "string" ? cf.country : null,
      Number.isSafeInteger(cf.asn) ? cf.asn : null,
      typeof cf.asOrganization === "string" ? cf.asOrganization.slice(0, 100) : null,
      await ipHash(env, request.headers.get("CF-Connecting-IP")),
    ),
    db.prepare("delete from uploads where created_at < ?").bind(now - retentionDays * dayMs),
  ]);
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
      const client = await identifyClient(env, request);
      if (client instanceof Response) return client;
      const commit = destination(collectionId);
      const entry = { client, collectionId, destination: commit.path };
      if (path === "/v1/upload-session") {
        const size = Number(request.headers.get("X-Upload-Size"));
        if (!Number.isSafeInteger(size) || size <= 0 || size > maxSessionBytes) {
          return reply(400, { error: "Invalid collection size" });
        }
        await logUpload(env, request, { ...entry, route: "session", size });
        const response = await sessionCall(env, "start", {}, new Uint8Array());
        const { session_id } = await response.json();
        if (typeof session_id !== "string" || !session_id) throw new Error("Invalid Dropbox session");
        return await nextChunk(env, { id: session_id, offset: 0, size, commit, expires: Date.now() + 7 * 86400000 });
      }
      await logUpload(env, request, { ...entry, route: "link" });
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
