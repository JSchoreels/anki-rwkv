import assert from "node:assert/strict";
import test from "node:test";
import worker from "./worker.mjs";

const collectionId = "f8098c7e-e2cd-461d-a57f-a9155a404e4d";
const now = new Date("2026-11-27T17:08:42.123Z");
// In-memory stand-in for the D1 binding: records every executed statement.
// `fail` makes statements whose SQL matches it throw; `count` answers first().
function fakeD1({fail, count = 0} = {}) {
  const executed = [];
  const statement = (sql, values = []) => ({
    sql, values,
    bind: (...args) => statement(sql, args),
    async run() { return db.execute([this]); },
    async first() { await db.execute([this]); return {n: count}; },
    async all() { await db.execute([this]); return {results: []}; },
  });
  const db = {
    executed,
    prepare: (sql) => statement(sql),
    async execute(statements) {
      if (statements.some(s => fail?.test(s.sql))) throw new Error("D1 failure");
      executed.push(...statements.map(({sql, values}) => ({sql, values})));
      return statements.map(() => ({success: true}));
    },
    batch: (statements) => db.execute(statements),
  };
  return db;
}

const snapshot = {
  path: `/Anki Data/anki-${collectionId}-2026-11-27T17-08-42.123Z.colpkg`,
  mode: "add", strict_conflict: true, autorename: true,
};

test("only issues links for new collection files in the campaign folder", async (t) => {
  const env = { DROPBOX_APP_KEY: "test", DROPBOX_REFRESH_TOKEN: "test", UPLOAD_LOG: fakeD1(), LOG_HASH_KEY: "test", UPLOAD_LIMIT: { limit: async () => ({success: true}) } };
  const request = (method = "POST", body) => new Request("https://worker.test/v1/upload-link", {method, body});
  const link = "https://content.dropboxapi.com/apitul/1/test";
  const calls = [];
  t.mock.method(globalThis, "fetch", async (url, options) => {
    assert.equal(options.redirect, "manual");
    calls.push({url, options});
    return Response.json(calls.length === 1 ? {access_token: "token"} : {link});
  });
  assert.equal((await worker.fetch(request("GET"), env)).status, 405);
  assert.equal((await worker.fetch(request("POST", "/arbitrary/path"), env)).status, 400);
  assert.equal((await worker.fetch(request(), {})).status, 503);
  assert.equal((await worker.fetch(request(), {...env, UPLOAD_LIMIT: {limit: async () => ({success: false})}})).status, 429);
  assert.equal(calls.length, 0);
  // Qt can send a zero-length stream with Content-Length: 0.
  const response = await worker.fetch(request("POST", new Uint8Array()), env);
  assert.equal(response.status, 200);
  assert.equal(response.headers.get("cache-control"), "no-store");
  assert.deepEqual(await response.json(), {link});
  assert.equal(calls.length, 2);
  assert.equal(calls[1].url, "https://api.dropboxapi.com/2/files/get_temporary_upload_link");
  const args = JSON.parse(calls[1].options.body);
  assert.match(args.commit_info.path, /^\/Anki Data\/anki-[0-9a-f-]{36}\.colpkg$/);
  assert.equal(args.commit_info.mode, "add");
  assert.equal(args.commit_info.strict_conflict, true);
  assert.equal(args.duration, 900);
});

test("repeat donations use the synced ID, UTC time and Dropbox conflict renaming", async (t) => {
  t.mock.timers.enable({ apis: ["Date"], now });
  const env = { DROPBOX_APP_KEY: "test", DROPBOX_REFRESH_TOKEN: "test", UPLOAD_LOG: fakeD1(), LOG_HASH_KEY: "test", UPLOAD_LIMIT: { limit: async () => ({success: true}) } };
  const commits = [];
  t.mock.method(globalThis, "fetch", async (url, options) => {
    if (url.endsWith("/oauth2/token")) return Response.json({access_token: "token", expires_in: 14400});
    commits.push(JSON.parse(options.body).commit_info);
    return Response.json({ link: "https://content.dropboxapi.com/apitul/1/test" });
  });
  const request = (id) => new Request("https://worker.test/v1/upload-link", {
    method: "POST", headers: { "X-Collection-ID": id },
  });
  for (const invalid of ["", "../another-folder"]) {
    assert.equal((await worker.fetch(request(invalid), env)).status, 400);
  }
  assert.equal((await worker.fetch(request(collectionId), env)).status, 200);
  assert.equal((await worker.fetch(request(collectionId), env)).status, 200);
  t.mock.timers.tick(1000);
  assert.equal((await worker.fetch(request(collectionId), env)).status, 200);
  assert.deepEqual(commits, [snapshot, snapshot, {...snapshot, path: snapshot.path.replace("42.123Z", "43.123Z")}]);
});

test("signed cursors stream sequential chunks into one campaign file", async (t) => {
  t.mock.timers.enable({ apis: ["Date"], now });
  const env = {
    DROPBOX_APP_KEY: "test", DROPBOX_REFRESH_TOKEN: "test", UPLOAD_LOG: fakeD1(), LOG_HASH_KEY: "test",
    UPLOAD_LIMIT: { limit: t.mock.fn(async () => ({ success: true })) },
  };
  const size = 8 * 1024 * 1024 + 3;
  const calls = [];
  const hash = "ab".repeat(32);
  t.mock.method(globalThis, "fetch", async (url, options) => {
    assert.equal(options.redirect, "manual");
    if (url.endsWith("/oauth2/token")) return Response.json({access_token: "token", expires_in: 14400});
    assert.equal(options.headers.Authorization, "Bearer token");
    const args = JSON.parse(options.headers["Dropbox-API-Arg"]);
    const bytes = await new Response(options.body).arrayBuffer();
    calls.push({url, args, size: bytes.byteLength});
    if (url.endsWith("/start")) return Response.json({session_id: "synthetic"});
    if (url.endsWith("/finish")) return Response.json({size, content_hash: hash});
    assert.ok(url.endsWith("/append_v2"));
    return Response.json(null);
  });
  const send = (route, headers, body) => worker.fetch(new Request("https://worker.test/v1/" + route, {
    method: "POST", headers, body,
  }), env);
  const start = await send("upload-session", {"X-Upload-Size": String(size), "X-Collection-ID": collectionId});
  const first = await start.json();
  assert.equal(first.offset, 0);
  assert.equal(first.chunk_size, size - 3);
  const sendChunk = (cursor, data) => send("upload-chunk", {
    Authorization: "Bearer " + cursor, "Content-Length": String(data.length),
  }, data);
  assert.equal((await sendChunk("invalid", new Uint8Array(3))).status, 403);
  const altered = btoa(JSON.stringify({offset: 0, size, commit: {path: "/other"}})) + "." + first.session.split(".")[1];
  assert.equal((await sendChunk(altered, new Uint8Array(3))).status, 403);
  assert.equal((await sendChunk(first.session, new Uint8Array(3))).status, 400);
  assert.equal(calls.length, 1);
  const next = await (await sendChunk(first.session, new Uint8Array(first.chunk_size))).json();
  assert.equal(next.offset, first.chunk_size);
  const receipt = await sendChunk(next.session, new Uint8Array(3));
  assert.deepEqual(await receipt.json(), {"content-hash": hash});
  assert.deepEqual(calls.map(c => c.size), [0, first.chunk_size, 3]);
  assert.deepEqual(calls.slice(1).map(c => c.args.cursor), [
    {session_id: "synthetic", offset: 0}, {session_id: "synthetic", offset: first.chunk_size},
  ]);
  assert.deepEqual(calls[2].args.commit, snapshot);
  assert.equal(env.UPLOAD_LIMIT.limit.mock.callCount(), 1);
});

test("a resent chunk that Dropbox already holds advances the cursor", async (t) => {
  t.mock.timers.enable({ apis: ["Date"], now });
  const env = { DROPBOX_APP_KEY: "test", DROPBOX_REFRESH_TOKEN: "test", UPLOAD_LOG: fakeD1(), LOG_HASH_KEY: "test", UPLOAD_LIMIT: { limit: async () => ({success: true}) } };
  const size = 8 * 1024 * 1024 + 3;
  let held = 0;
  t.mock.method(globalThis, "fetch", async (url, options) => {
    if (url.endsWith("/oauth2/token")) return Response.json({access_token: "token", expires_in: 14400});
    if (url.endsWith("/start")) return Response.json({session_id: "synthetic"});
    const {offset} = JSON.parse(options.headers["Dropbox-API-Arg"]).cursor;
    const bytes = (await new Response(options.body).arrayBuffer()).byteLength;
    if (offset !== held) {
      return Response.json({error_summary: "incorrect_offset/", error: {".tag": "incorrect_offset", correct_offset: held}}, {status: 409});
    }
    held += bytes;
    return Response.json(null);
  });
  const send = (route, headers, body) => worker.fetch(new Request("https://worker.test/v1/" + route, {
    method: "POST", headers, body,
  }), env);
  const first = await (await send("upload-session", {"X-Upload-Size": String(size)})).json();
  const chunk = () => send("upload-chunk", {
    Authorization: "Bearer " + first.session, "Content-Length": String(first.chunk_size),
  }, new Uint8Array(first.chunk_size));
  const sent = await (await chunk()).json();
  // The reply to the first attempt was lost: the client resends the same chunk.
  const resent = await chunk();
  assert.equal(resent.status, 200);
  assert.equal((await resent.json()).offset, sent.offset);
  // Any other offset mismatch still fails.
  held += 1;
  assert.equal((await chunk()).status, 502);
});

const link = "https://content.dropboxapi.com/apitul/1/test";
const ip = "203.0.113.7";
const logEnv = (db, extra = {}) => ({
  DROPBOX_APP_KEY: "test", DROPBOX_REFRESH_TOKEN: "test", LOG_HASH_KEY: "test", UPLOAD_LOG: db,
  UPLOAD_LIMIT: { limit: async () => ({success: true}) },
  CLIENT_KEYS: JSON.stringify({
    "anki-desktop-key": {client: "anki-desktop"},
    "old-key": {client: "old-build", revoked: true},
    "capped-key": {client: "capped", daily_limit: 2},
  }),
  ...extra,
});
const mockDropbox = (t) => {
  const calls = [];
  t.mock.method(globalThis, "fetch", async (url, options) => {
    if (url.endsWith("/oauth2/token")) return Response.json({access_token: "token", expires_in: 14400});
    calls.push({url, options});
    if (url.endsWith("/start")) return Response.json({session_id: "synthetic"});
    return Response.json({link});
  });
  return calls;
};
const requestLink = (env, headers = {}, route = "upload-link") => worker.fetch(new Request("https://worker.test/v1/" + route, {
  method: "POST", headers: {"CF-Connecting-IP": ip, ...headers},
}), env);
const inserts = (db) => db.executed.filter(s => s.sql.startsWith("insert"));

test("legacy clients are logged before the link is issued, without the raw IP", async (t) => {
  t.mock.timers.enable({ apis: ["Date"], now });
  const calls = mockDropbox(t);
  const db = fakeD1();
  const response = await requestLink(logEnv(db), {"X-Collection-ID": collectionId, "User-Agent": "x".repeat(300)});
  assert.equal(response.status, 200);
  assert.equal(calls.length, 1);
  const rows = inserts(db);
  assert.equal(rows.length, 1);
  const [createdAt, route, client, version, agent, id, path, size, country, asn, asOrg, ipHash] = rows[0].values;
  assert.deepEqual([createdAt, route, client, version, id, path, size, country, asn, asOrg],
    [now.getTime(), "link", "legacy", null, collectionId, snapshot.path, null, null, null, null]);
  assert.equal(JSON.parse(calls[0].options.body).commit_info.path, path);
  assert.equal(agent.length, 200);
  assert.match(ipHash, /^[0-9a-f]{32}$/);
  for (const statement of db.executed) {
    assert.ok(!statement.values.some(v => String(v).includes(ip)));
  }
  const retention = db.executed.find(s => s.sql.startsWith("delete"));
  assert.deepEqual(retention.values, [now.getTime() - 90 * 86400000]);
  // The same IP hashes to the same value; a missing header logs null.
  await requestLink(logEnv(db));
  assert.equal(inserts(db)[1].values[11], ipHash);
  await worker.fetch(new Request("https://worker.test/v1/upload-link", {method: "POST"}), logEnv(db));
  assert.equal(inserts(db)[2].values[11], null);
});

test("known client keys are logged with their registry name and version", async (t) => {
  mockDropbox(t);
  const db = fakeD1();
  const env = logEnv(db);
  assert.equal((await requestLink(env, {"X-Campaign-Client": "anki-desktop-key", "X-Campaign-Client-Version": "25.09.2 rwkv"})).status, 200);
  assert.equal((await requestLink(env, {"X-Campaign-Client": "anki-desktop-key", "X-Campaign-Client-Version": "v".repeat(65)})).status, 200);
  assert.equal((await requestLink(env, {"X-Campaign-Client": "anki-desktop-key", "X-Campaign-Client-Version": "veré"})).status, 200);
  assert.deepEqual(inserts(db).map(s => s.values.slice(2, 4)), [
    ["anki-desktop", "25.09.2 rwkv"], ["anki-desktop", null], ["anki-desktop", null],
  ]);
});

test("a session logs its route and size before Dropbox starts it", async (t) => {
  const calls = mockDropbox(t);
  const db = fakeD1();
  const response = await requestLink(logEnv(db), {"X-Campaign-Client": "anki-desktop-key", "X-Upload-Size": "200000000"}, "upload-session");
  assert.equal(response.status, 200);
  assert.equal(calls.length, 1);
  assert.deepEqual(inserts(db)[0].values.slice(1, 3), ["session", "anki-desktop"]);
  assert.equal(inserts(db)[0].values[7], 200000000);
});

test("unknown, empty and revoked client keys are refused before Dropbox", async (t) => {
  const calls = mockDropbox(t);
  const db = fakeD1();
  const env = logEnv(db);
  for (const key of ["unknown", "", "__proto__", "toString"]) {
    const response = await requestLink(env, {"X-Campaign-Client": key});
    assert.equal(response.status, 403);
    assert.deepEqual(await response.json(), {error: "Unknown client key"});
  }
  for (const route of ["upload-link", "upload-session"]) {
    const response = await requestLink(env, {"X-Campaign-Client": "old-key", "X-Upload-Size": "10"}, route);
    assert.equal(response.status, 403);
    assert.deepEqual(await response.json(), {error: "This client can no longer upload"});
  }
  assert.equal(calls.length, 0);
  assert.equal(db.executed.length, 0);
});

test("a client's daily limit counts its log rows from the last 24 hours", async (t) => {
  t.mock.timers.enable({ apis: ["Date"], now });
  const calls = mockDropbox(t);
  const full = fakeD1({count: 2});
  const response = await requestLink(logEnv(full), {"X-Campaign-Client": "capped-key"});
  assert.equal(response.status, 429);
  assert.deepEqual(await response.json(), {error: "Try again later"});
  assert.equal(calls.length, 0);
  assert.deepEqual(full.executed.map(s => s.values), [["capped", now.getTime() - 86400000]]);
  const open = fakeD1({count: 1});
  assert.equal((await requestLink(logEnv(open), {"X-Campaign-Client": "capped-key"})).status, 200);
  assert.equal(inserts(open)[0].values[2], "capped");
});

test("an invalid client registry or missing log configuration disables uploads", async (t) => {
  const calls = mockDropbox(t);
  for (const keys of ["{not json", "[]", "null", JSON.stringify({k: {revoked: true}}), JSON.stringify({k: {client: "c", daily_limit: "5"}})]) {
    const response = await requestLink(logEnv(fakeD1(), {CLIENT_KEYS: keys}));
    assert.equal(response.status, 503);
    assert.deepEqual(await response.json(), {error: "Campaign uploads are unavailable"});
  }
  assert.equal((await requestLink(logEnv(undefined))).status, 503);
  assert.equal((await requestLink(logEnv(fakeD1(), {LOG_HASH_KEY: ""}))).status, 503);
  // No registry at all is an empty one: legacy clients still upload.
  assert.equal((await requestLink(logEnv(fakeD1(), {CLIENT_KEYS: undefined}))).status, 200);
  assert.equal((await requestLink(logEnv(fakeD1(), {CLIENT_KEYS: undefined}), {"X-Campaign-Client": "anki-desktop-key"})).status, 403);
  assert.equal(calls.length, 1);
});

test("a failed log write issues no link or session", async (t) => {
  const calls = mockDropbox(t);
  const db = fakeD1({fail: /^insert/});
  for (const route of ["upload-link", "upload-session"]) {
    const response = await requestLink(logEnv(db), {"X-Upload-Size": "10"}, route);
    assert.equal(response.status, 502);
    assert.deepEqual(await response.json(), {error: "Dropbox upload unavailable"});
  }
  assert.equal(calls.length, 0);
});

test("the final chunk records the content hash, and a failed update keeps the receipt", async (t) => {
  t.mock.timers.enable({ apis: ["Date"], now });
  const hash = "cd".repeat(32);
  t.mock.method(globalThis, "fetch", async (url) => {
    if (url.endsWith("/oauth2/token")) return Response.json({access_token: "token", expires_in: 14400});
    if (url.endsWith("/start")) return Response.json({session_id: "synthetic"});
    return Response.json({size: 3, content_hash: hash});
  });
  const errors = t.mock.method(console, "error", () => {});
  for (const [db, recorded] of [[fakeD1(), true], [fakeD1({fail: /^update/}), false]]) {
    const env = logEnv(db);
    const start = await (await requestLink(env, {"X-Upload-Size": "3", "X-Collection-ID": collectionId}, "upload-session")).json();
    const receipt = await worker.fetch(new Request("https://worker.test/v1/upload-chunk", {
      method: "POST", headers: {Authorization: "Bearer " + start.session, "Content-Length": "3"}, body: new Uint8Array(3),
    }), env);
    assert.equal(receipt.status, 200);
    assert.deepEqual(await receipt.json(), {"content-hash": hash});
    const updates = db.executed.filter(s => s.sql.startsWith("update"));
    assert.deepEqual(updates.map(s => s.values), recorded ? [[hash, now.getTime(), snapshot.path]] : []);
  }
  assert.equal(errors.mock.callCount(), 1);
  const logged = JSON.stringify(errors.mock.calls[0].arguments);
  assert.ok(!logged.includes("Anki Data") && !logged.includes("token"));
});
