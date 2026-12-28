import assert from "node:assert/strict";
import fs from "node:fs";
import os from "node:os";
import path from "node:path";
import { Quota, retryAfter, transport } from "../../src/legion/worker/pi/quota.mjs";

const start = Date.parse("2026-01-01T00:00:00Z");
assert.equal(retryAfter("5", start), 5000);
assert.equal(retryAfter(new Date(start + 5000).toUTCString(), start), 5000);
assert.equal(retryAfter("1.5", start), 86400000);
assert.equal(retryAfter("tomorrow", start), 86400000);
assert.equal(retryAfter("99999999999999999999999", start), Number.MAX_SAFE_INTEGER - start);

const dir = fs.mkdtempSync(path.join(os.tmpdir(), "pi-capacity-"));
const file = path.join(dir, "quota.sqlite3");
const model = {id: "synthetic", tag: "pinned"};
const options = {model, turns: 2, dispatchId: "synthetic"};
const url = "https://openrouter.ai/api/v1/chat/completions";
const post = {method: "POST", body: "{}"};
const realNow = Date.now;
let clock = start;
Date.now = () => clock;
try {
  for (const [code, expected] of [["account_rate_limit", "account"], ["endpoint_overloaded", "endpoint"], [429, "unknown"]]) {
    const quota = new Quota(file);
    const stats = {requests: 0, rate_limits: 0, retries: 0};
    const io = transport({...options, deadline: clock + 5000}, stats, quota, async () =>
      Response.json({error: {code, metadata: {endpoint: model.tag, model: model.id}, message: "untrusted text"}},
        {status: 429, headers: {"Retry-After": "5"}}));
    assert.equal((await io.request(url, post)).status, 429);
    assert.equal(stats.requests, 1);
    assert.equal(stats.limit_scope, expected);
    assert.equal(stats.retry_at_ms, clock + 5000);
    quota.close();
    const restarted = new Quota(file);
    assert.throws(() => restarted.reserve(0, options), /cooldown/);
    const alternative = {model: {id: "other", tag: "other"}};
    if (expected === "endpoint") restarted.release(restarted.reserve(0, alternative));
    else assert.throws(() => restarted.reserve(0, alternative), /cooldown/);
    assert.equal(JSON.stringify(restarted.db.prepare("SELECT * FROM pi_log").all()).includes("untrusted text"), false);
    clock += 5000;
    restarted.release(restarted.reserve(0, options));
    restarted.close();
  }
  const quota = new Quota(file);
  const stats = {requests: 0, rate_limits: 0, retries: 0};
  const io = transport(options, stats, quota, async () => {
    return Response.json({error: {code: "endpoint_overloaded", metadata: {endpoint: model.tag, model: model.id}}},
      {status: 429, headers: {"Retry-After": "5"}});
  }, async delay => { clock += delay; });
  assert.equal((await io.request(url, post)).status, 429);
  assert.equal(stats.requests, 2);
  assert.equal(stats.retries, 1);
  quota.close();
} finally {
  Date.now = realNow;
  fs.rmSync(dir, {recursive: true});
}
