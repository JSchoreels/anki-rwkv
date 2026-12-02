import assert from "node:assert/strict";
import test from "node:test";
import worker from "./worker.mjs";

const collectionId = "f8098c7e-e2cd-461d-a57f-a9155a404e4d";
const now = new Date("2026-11-27T17:08:42.123Z");
const uniqueError = "D1_ERROR: UNIQUE constraint failed: uploads.destination: SQLITE_CONSTRAINT";
// In-memory stand-in for the D1 binding: records every executed statement.
// A batch is atomic: if any statement throws, none is recorded. `fail` makes
// statements whose SQL matches it throw `error`; first() answers null. The
// unique index on uploads.destination is enforced (insert values[6]).
// `consents` keeps every row the consents insert adds (the table is append-only):
// (collection_id, public_sharing, recorded_at, client, client_version, text_version, destination).
// `attempts` counts executed batches and single statements, failed ones included.
function fakeD1({fail, error = "D1 failure"} = {}) {
  const executed = [];
  const consents = [];
  const destinations = new Set();
  const statement = (sql, values = []) => ({
    sql, values,
    bind: (...args) => statement(sql, args),
    async run() { return db.execute([this]); },
    async first() { await db.execute([this]); return null; },
    async all() { await db.execute([this]); return {results: []}; },
  });
  const db = {
    executed, consents, attempts: 0,
    prepare: (sql) => statement(sql),
    async execute(statements) {
      db.attempts += 1;
      if (statements.some(s => fail?.test(s.sql))) throw new Error(error);
      const added = statements.filter(s => s.sql.startsWith("insert into uploads")).map(s => s.values[6]);
      if (added.some((path, i) => destinations.has(path) || added.indexOf(path) !== i)) throw new Error(uniqueError);
      for (const path of added) destinations.add(path);
      executed.push(...statements.map(({sql, values}) => ({sql, values})));
      for (const s of statements) if (s.sql.startsWith("insert into consents")) consents.push(s.values);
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

test("repeat donations use the synced ID and UTC time, one ms later when the millisecond is taken", async (t) => {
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
  // The second request in the same millisecond is logged and named 1 ms later: every request gets its own file.
  assert.deepEqual(commits, [snapshot, {...snapshot, path: snapshot.path.replace("42.123Z", "42.124Z")},
    {...snapshot, path: snapshot.path.replace("42.123Z", "43.123Z")}]);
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

test("requests without labels are logged before the link is issued, without the raw IP", async (t) => {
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
    [now.getTime(), "link", null, null, collectionId, snapshot.path, null, null, null, null]);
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

test("client labels are logged as given, or as null when invalid, and never refuse a request", async (t) => {
  const calls = mockDropbox(t);
  const db = fakeD1();
  const env = logEnv(db);
  const labels = [
    [{"X-Campaign-Client": "anki-desktop", "X-Campaign-Client-Version": "25.09.2 rwkv"}, ["anki-desktop", "25.09.2 rwkv"]],
    [{"X-Campaign-Client": "c".repeat(65), "X-Campaign-Client-Version": "v".repeat(65)}, [null, null]],
    [{"X-Campaign-Client": "cl\u00e9ent", "X-Campaign-Client-Version": "ver\u00e9"}, [null, null]],
    [{"X-Campaign-Client": "", "X-Campaign-Client-Version": "1"}, [null, "1"]],
    [{"X-Campaign-Client": "c".repeat(64)}, ["c".repeat(64), null]],
  ];
  for (const [headers] of labels) assert.equal((await requestLink(env, headers)).status, 200);
  assert.deepEqual(inserts(db).map(s => s.values.slice(2, 4)), labels.map(([, logged]) => logged));
  assert.equal(calls.length, labels.length);
});

test("a session logs its route and size before Dropbox starts it", async (t) => {
  const calls = mockDropbox(t);
  const db = fakeD1();
  const response = await requestLink(logEnv(db), {"X-Campaign-Client": "anki-desktop", "X-Upload-Size": "200000000"}, "upload-session");
  assert.equal(response.status, 200);
  assert.equal(calls.length, 1);
  assert.deepEqual(inserts(db)[0].values.slice(1, 3), ["session", "anki-desktop"]);
  assert.equal(inserts(db)[0].values[7], 200000000);
});

test("missing log configuration disables uploads", async (t) => {
  const calls = mockDropbox(t);
  assert.equal((await requestLink(logEnv(undefined))).status, 503);
  assert.equal((await requestLink(logEnv(fakeD1(), {LOG_HASH_KEY: ""}))).status, 503);
  assert.equal(calls.length, 0);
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

const uploadsRows = (db) => db.executed.filter(s => s.sql.startsWith("insert into uploads"));

test("public sharing answers are logged on uploads, and consents keep one row per answered request", async (t) => {
  t.mock.timers.enable({ apis: ["Date"], now });
  const calls = mockDropbox(t);
  const db = fakeD1();
  const env = logEnv(db);
  const client = {"X-Campaign-Client": "anki-desktop", "X-Campaign-Client-Version": "25.09.2 rwkv"};
  const send = (sharing, route = "upload-link") => requestLink(env, {
    ...client, "X-Collection-ID": collectionId, "X-Upload-Size": "10",
    ...(sharing === undefined ? {} : {"X-Campaign-Public-Sharing": sharing}),
  }, route);
  for (const [sharing, route] of [["yes"], ["yes", "upload-session"], ["yes"], [undefined], ["no"], ["no"], ["yes", "upload-session"]]) {
    assert.equal((await send(sharing, route)).status, 200);
    t.mock.timers.tick(1000);
  }
  assert.equal(calls.length, 7);
  assert.deepEqual(uploadsRows(db).map(s => s.values[12]), [1, 1, 1, null, 0, 0, 1]);
  const at = (seconds) => now.getTime() + seconds * 1000;
  const path = (seconds) => snapshot.path.replace("42.123Z", `${42 + seconds}.123Z`);
  // Every answered request adds a row with its own file; the absent header adds none.
  const row = (sharing, seconds) => [collectionId, sharing, at(seconds), "anki-desktop", "25.09.2 rwkv", null, path(seconds)];
  assert.deepEqual(db.consents, [row(1, 0), row(1, 1), row(1, 2), row(0, 4), row(0, 5), row(1, 6)]);
  // Each consents row names the same file as the upload row of its request.
  const uploadPaths = uploadsRows(db).map(s => s.values[6]);
  for (const consent of db.consents) assert.ok(uploadPaths.includes(consent[6]));
  assert.equal(db.executed.filter(s => s.sql.startsWith("insert into consents")).length, 6);
});

test("an answer without a collection ID is logged on uploads only", async (t) => {
  mockDropbox(t);
  const db = fakeD1();
  for (const sharing of ["yes", "no"]) {
    assert.equal((await requestLink(logEnv(db), {"X-Campaign-Public-Sharing": sharing})).status, 200);
  }
  assert.deepEqual(uploadsRows(db).map(s => s.values[12]), [1, 0]);
  assert.ok(!db.executed.some(s => s.sql.startsWith("insert into consents")));
});

test("an inexact public sharing answer is refused before Dropbox or the log", async (t) => {
  const calls = mockDropbox(t);
  const db = fakeD1();
  for (const route of ["upload-link", "upload-session"]) {
    for (const sharing of ["", "Yes", "YES", "No", "true", "1", "0", "yes,no", "oui"]) {
      const response = await requestLink(logEnv(db), {
        "X-Collection-ID": collectionId, "X-Upload-Size": "10", "X-Campaign-Public-Sharing": sharing,
      }, route);
      assert.equal(response.status, 400);
      assert.deepEqual(await response.json(), {error: "Invalid public sharing flag"});
    }
  }
  assert.equal(calls.length, 0);
  assert.deepEqual(db.executed, []);
});

test("the consent text version is logged on uploads and on each request's consents row", async (t) => {
  t.mock.timers.enable({ apis: ["Date"], now });
  const calls = mockDropbox(t);
  const db = fakeD1();
  const env = logEnv(db);
  const send = (sharing, text, route = "upload-link") => requestLink(env, {
    "X-Collection-ID": collectionId, "X-Upload-Size": "10",
    ...(sharing === undefined ? {} : {"X-Campaign-Public-Sharing": sharing}),
    ...(text === undefined ? {} : {"X-Campaign-Consent-Text": text}),
  }, route);
  const steps = [
    ["yes", undefined], ["yes", undefined, "upload-session"], ["yes", "dx-consent-v1"],
    ["yes", "dx-consent-v1", "upload-session"], [undefined, "dx-consent-v2"], ["yes", "dx-consent-v2"],
    ["no", "dx-consent-v2", "upload-session"], ["no", undefined], ["no", undefined], ["yes", "A.b_9-" + "z".repeat(26)],
  ];
  for (const [sharing, text, route] of steps) {
    assert.equal((await send(sharing, text, route)).status, 200);
    t.mock.timers.tick(1000);
  }
  assert.equal(calls.length, steps.length);
  assert.deepEqual(uploadsRows(db).map(s => s.values.slice(12)), steps.map(([sharing, text]) => [
    sharing === undefined ? null : Number(sharing === "yes"), text ?? null,
  ]));
  const at = (seconds) => now.getTime() + seconds * 1000;
  const path = (seconds) => snapshot.path.replace("42.123Z", `${42 + seconds}.123Z`);
  // One row per answered request, with its own version (null when absent) and file.
  assert.deepEqual(db.consents.map(([, sharing, recorded, , , text, destination]) => [sharing, recorded, text, destination]),
    steps.flatMap(([sharing, text], i) => sharing === undefined ? [] : [[
      Number(sharing === "yes"), at(i), text ?? null, path(i),
    ]]));
  // A version without a public sharing answer adds no consents statement.
  assert.equal(db.executed.filter(s => s.sql.startsWith("insert into consents")).length, steps.length - 1);
});

test("an invalid consent text version is refused before Dropbox or the log", async (t) => {
  const calls = mockDropbox(t);
  const db = fakeD1();
  for (const route of ["upload-link", "upload-session"]) {
    for (const text of ["", "x".repeat(33), "dx consent", "dx/consent", "dx-consent-v1,", "versión"]) {
      const response = await requestLink(logEnv(db), {
        "X-Collection-ID": collectionId, "X-Upload-Size": "10",
        "X-Campaign-Public-Sharing": "yes", "X-Campaign-Consent-Text": text,
      }, route);
      assert.equal(response.status, 400);
      assert.deepEqual(await response.json(), {error: "Invalid consent text version"});
    }
  }
  assert.equal(calls.length, 0);
  assert.deepEqual(db.executed, []);
});

test("the file format names the extension for links and sessions, and defaults to colpkg", async (t) => {
  t.mock.timers.enable({ apis: ["Date"], now });
  const calls = mockDropbox(t);
  const db = fakeD1();
  const send = (route, headers) => requestLink(logEnv(db), {"X-Upload-Size": "10", ...headers}, route);
  const revlog = snapshot.path.replace(/\.colpkg$/, ".revlog");
  // Date is frozen: a repeat of the same name moves 1 ms later per earlier holder.
  const ms = (path, n) => path.replace("42.123Z", `42.${123 + n}Z`);
  const steps = [
    ["upload-link", {"X-Collection-ID": collectionId, "X-Campaign-Format": "revlog"}, revlog],
    ["upload-session", {"X-Collection-ID": collectionId, "X-Campaign-Format": "revlog"}, ms(revlog, 1)],
    ["upload-link", {"X-Collection-ID": collectionId, "X-Campaign-Format": "colpkg"}, snapshot.path],
    ["upload-session", {"X-Collection-ID": collectionId}, ms(snapshot.path, 1)],
    ["upload-link", {"X-Collection-ID": collectionId}, ms(snapshot.path, 2)],
  ];
  for (const [route, headers] of steps) assert.equal((await send(route, headers)).status, 200);
  assert.deepEqual(uploadsRows(db).map(s => s.values[6]), steps.map(([, , path]) => path));
  assert.equal(JSON.parse(calls[0].options.body).commit_info.path, revlog);
  // Without a collection ID the random name takes the format's extension too.
  for (const route of ["upload-link", "upload-session"]) {
    assert.equal((await send(route, {"X-Campaign-Format": "revlog"})).status, 200);
  }
  for (const path of uploadsRows(db).slice(-2).map(s => s.values[6])) {
    assert.match(path, /^\/Anki Data\/anki-[0-9a-f-]{36}\.revlog$/);
  }
});

test("a revlog session commits under the revlog name", async (t) => {
  t.mock.timers.enable({ apis: ["Date"], now });
  const commits = [];
  t.mock.method(globalThis, "fetch", async (url, options) => {
    if (url.endsWith("/oauth2/token")) return Response.json({access_token: "token", expires_in: 14400});
    if (url.endsWith("/start")) return Response.json({session_id: "synthetic"});
    commits.push(JSON.parse(options.headers["Dropbox-API-Arg"]).commit);
    return Response.json({size: 3, content_hash: "ef".repeat(32)});
  });
  const env = logEnv(fakeD1());
  const start = await (await requestLink(env, {
    "X-Upload-Size": "3", "X-Collection-ID": collectionId, "X-Campaign-Format": "revlog",
  }, "upload-session")).json();
  // The chunk request carries no format header: the signed cursor holds the path.
  const receipt = await worker.fetch(new Request("https://worker.test/v1/upload-chunk", {
    method: "POST", headers: {Authorization: "Bearer " + start.session, "Content-Length": "3"}, body: new Uint8Array(3),
  }), env);
  assert.equal(receipt.status, 200);
  assert.deepEqual(commits, [{...snapshot, path: snapshot.path.replace(/\.colpkg$/, ".revlog")}]);
});

test("an invalid file format is refused before Dropbox or the log", async (t) => {
  const calls = mockDropbox(t);
  const db = fakeD1();
  for (const route of ["upload-link", "upload-session"]) {
    for (const format of ["", "Revlog", "REVLOG", "Colpkg", "zip", "apkg", ".revlog", "revlog,colpkg", "../x"]) {
      const response = await requestLink(logEnv(db), {
        "X-Collection-ID": collectionId, "X-Upload-Size": "10",
        "X-Campaign-Public-Sharing": "yes", "X-Campaign-Format": format,
      }, route);
      assert.equal(response.status, 400);
      assert.deepEqual(await response.json(), {error: "Invalid file format"});
    }
  }
  assert.equal(calls.length, 0);
  assert.deepEqual(db.executed, []);
});

test("a failed consents write issues no link or session", async (t) => {
  const calls = mockDropbox(t);
  const db = fakeD1({fail: /^insert into consents/});
  for (const route of ["upload-link", "upload-session"]) {
    const response = await requestLink(logEnv(db), {
      "X-Collection-ID": collectionId, "X-Upload-Size": "10", "X-Campaign-Public-Sharing": "yes",
    }, route);
    assert.equal(response.status, 502);
  }
  assert.equal(calls.length, 0);
  assert.deepEqual(db.executed, []);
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

test("cross-client: a Helper upload without the header leaves no consent, a later fork yes covers only its own file, a no withdraws", async (t) => {
  t.mock.timers.enable({ apis: ["Date"], now });
  const calls = mockDropbox(t);
  const db = fakeD1();
  const env = logEnv(db);
  const helper = {"X-Campaign-Client": "fsrs4anki-helper", "X-Campaign-Client-Version": "26.11.30"};
  const fork = {"X-Campaign-Client": "anki-desktop", "X-Campaign-Client-Version": "25.09.2 rwkv"};
  const steps = [
    [helper, {}, "upload-link"],
    [fork, {"X-Campaign-Public-Sharing": "yes", "X-Campaign-Consent-Text": "dx-consent-v1"}, "upload-session"],
    [helper, {"X-Campaign-Public-Sharing": "yes", "X-Campaign-Consent-Text": "dx-consent-v2"}, "upload-link"],
    [fork, {"X-Campaign-Public-Sharing": "no", "X-Campaign-Consent-Text": "dx-consent-v1"}, "upload-link"],
  ];
  for (const [client, answer, route] of steps) {
    const response = await requestLink(env, {...client, ...answer, "X-Collection-ID": collectionId, "X-Upload-Size": "10"}, route);
    assert.equal(response.status, 200);
    t.mock.timers.tick(1000);
  }
  assert.equal(calls.length, steps.length);
  const at = (seconds) => now.getTime() + seconds * 1000;
  const path = (seconds) => snapshot.path.replace("42.123Z", `${42 + seconds}.123Z`);
  assert.deepEqual(uploadsRows(db).map(s => s.values[6]), [path(0), path(1), path(2), path(3)]);
  assert.deepEqual(db.consents, [
    [collectionId, 1, at(1), "anki-desktop", "25.09.2 rwkv", "dx-consent-v1", path(1)],
    [collectionId, 1, at(2), "fsrs4anki-helper", "26.11.30", "dx-consent-v2", path(2)],
    [collectionId, 0, at(3), "anki-desktop", "25.09.2 rwkv", "dx-consent-v1", path(3)],
  ]);
  // The Helper file uploaded without the header is covered by no consents row.
  assert.ok(!db.consents.some(row => row.includes(path(0))));
});

test("a same-millisecond request without the header cannot share a destination with a consented one", async (t) => {
  t.mock.timers.enable({ apis: ["Date"], now });
  const commits = [];
  t.mock.method(globalThis, "fetch", async (url, options) => {
    if (url.endsWith("/oauth2/token")) return Response.json({access_token: "token", expires_in: 14400});
    if (url.endsWith("/start")) return Response.json({session_id: "synthetic"});
    if (url.endsWith("/finish")) {
      commits.push(JSON.parse(options.headers["Dropbox-API-Arg"]).commit.path);
      return Response.json({size: 3, content_hash: "ef".repeat(32)});
    }
    commits.push(JSON.parse(options.body).commit_info.path);
    return Response.json({link});
  });
  const db = fakeD1();
  const env = logEnv(db);
  const helper = await requestLink(env, {
    "X-Campaign-Client": "fsrs4anki-helper", "X-Collection-ID": collectionId,
  });
  assert.equal(helper.status, 200);
  const fork = await (await requestLink(env, {
    "X-Campaign-Client": "anki-desktop", "X-Collection-ID": collectionId, "X-Upload-Size": "3",
    "X-Campaign-Public-Sharing": "yes", "X-Campaign-Consent-Text": "dx-consent-v4",
  }, "upload-session")).json();
  const receipt = await worker.fetch(new Request("https://worker.test/v1/upload-chunk", {
    method: "POST", headers: {Authorization: "Bearer " + fork.session, "Content-Length": "3"}, body: new Uint8Array(3),
  }), env);
  assert.equal(receipt.status, 200);
  const later = snapshot.path.replace("42.123Z", "42.124Z");
  assert.deepEqual(uploadsRows(db).map(s => s.values[6]), [snapshot.path, later]);
  assert.deepEqual(uploadsRows(db).map(s => s.values[0]), [now.getTime(), now.getTime() + 1]);
  assert.deepEqual(db.consents, [
    [collectionId, 1, now.getTime() + 1, "anki-desktop", null, "dx-consent-v4", later],
  ]);
  assert.deepEqual(commits, [snapshot.path, later]);
});

test("a destination that stays taken answers 502 after 5 attempts, without Dropbox", async (t) => {
  const calls = mockDropbox(t);
  const db = fakeD1({fail: /^insert into uploads/, error: uniqueError});
  for (const route of ["upload-link", "upload-session"]) {
    const before = db.attempts;
    const response = await requestLink(logEnv(db), {"X-Collection-ID": collectionId, "X-Upload-Size": "10"}, route);
    assert.equal(response.status, 502);
    assert.deepEqual(await response.json(), {error: "Dropbox upload unavailable"});
    assert.equal(db.attempts - before, 5);
  }
  assert.equal(calls.length, 0);
  assert.deepEqual(db.executed, []);
});

test("any other log failure is not retried", async (t) => {
  const calls = mockDropbox(t);
  const db = fakeD1({fail: /^insert into uploads/, error: "D1_ERROR: database is locked"});
  for (const route of ["upload-link", "upload-session"]) {
    const before = db.attempts;
    const response = await requestLink(logEnv(db), {"X-Collection-ID": collectionId, "X-Upload-Size": "10"}, route);
    assert.equal(response.status, 502);
    assert.equal(db.attempts - before, 1);
  }
  assert.equal(calls.length, 0);
});
