import assert from "node:assert/strict";
import fs from "node:fs";
import os from "node:os";
import path from "node:path";
import { run } from "../../src/legion/worker/pi/runner.mjs";
import { Quota } from "../../src/legion/worker/pi/quota.mjs";

const root = fs.mkdtempSync(path.join(os.tmpdir(), "pi-direct-"));
const cwd = process.cwd();
process.chdir(root);
try {
  const options = {
    opencode: "/usr/bin/fixture", model: {provider: "opencode", id: "opencode/hy4-flash-free", tag: "opencode"},
    report: "report.txt", db: "opencode.db", private: true, approvalExpiry: "2099-01-01",
    task: "Synthetic review", key: "fixture-key", instructions: [], readable: [], owned: [],
    gate: null, turns: 1, context: 65536, maxTokens: 8192,
  };
  const part = {messageID: "message"};
  const event = (type, fields = {}) => JSON.stringify({type, sessionID: "session", part: {...part, ...fields}});
  const start = event("step_start");
  const text = event("text", {text: "Reviewed."});
  const finish = event("step_finish", {reason: "stop", cost: 0, tokens: {input: 10, output: 4}});
  const runClient = (events, overrides = {}) => run({...options, ...overrides}, () => assert.fail("network"),
    () => ({stdout: events.join("\n"), status: 0}));
  for (const [events, error] of [
    [[start, text], "incomplete_stream"],
    [[start, text, event("tool_use"), finish], "unexpected_event"],
    [[start, text, finish, start], "incomplete_stream"],
    [[start, text, event("step_finish", {reason: "stop", cost: 1})], "unexpected_charge"],
    [[start, event("text", {text: options.key}), finish], "credential_in_output"],
  ]) {
    const stats = await runClient(events);
    assert.equal(stats.error, error);
    assert.equal(fs.existsSync(options.report), false);
    assert.equal(JSON.stringify(stats).includes(options.key), false);
  }
  const stale = await runClient([start, text, finish], {approvalExpiry: "2000-01-01"});
  assert.equal(stale.error, "privacy_ineligible");
  assert.equal(stale.requests, 0);
  const reviewed = await runClient([start, text, finish]);
  assert.equal(reviewed.error, null);
  assert.equal(fs.readFileSync(options.report, "utf8"), "Reviewed.\n");
  const groq = {...options, model: {provider: "groq", id: "qwen/qwen3.8-27b", effort: "low", tag: "groq"},
    db: "groq.db", turns: 3};
  const missing = await run(groq, async url => {
    assert.equal(url, "https://api.groq.com/openai/v1/models");
    return Response.json({data: []});
  });
  assert.equal(missing.error, "no_eligible_endpoint");
  assert.equal(missing.requests, 0);
  let now = 0;
  const quota = new Quota("limits.db", () => now, "groq");
  quota.release(quota.reserve(7000));
  assert.throws(() => quota.reserve(1001), /rate_limited/);
  now += 60001;
  quota.release(quota.reserve(1001));
  quota.close();
} finally {
  process.chdir(cwd);
  fs.rmSync(root, {recursive: true, force: true});
}
