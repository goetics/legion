import assert from "node:assert/strict";
import fs from "node:fs";
import os from "node:os";
import { spawnSync } from "node:child_process";
import path from "node:path";
import { run } from "../../src/legion/worker/pi/runner.mjs";
import { Quota } from "../../src/legion/worker/pi/quota.mjs";

const dir = fs.mkdtempSync(path.join(os.tmpdir(), "pi-replay-"));
process.chdir(dir);
const config = {
  model: { id: "nvidia/nemotron-3.5-lightning:free", tag: "nvidia/nvfp4", effort: "low", reasoning: "disabled" },
  key: "fixture-only", task: "Set x to two.", taskId: "replay", readable: ["a.py", "locked.py"],
  owned: ["a.py"], instructions: ["AGENTS.md"], gate: "python3 -c 'from a import x; assert x == 2'",
  context: 65536, maxTokens: 4096, turns: 8, report: "report.txt", db: "coord.sqlite3",
};
fs.writeFileSync("AGENTS.md", "Keep locked.py intact.");
fs.writeFileSync("a.py", "x = 1\n");
fs.writeFileSync("locked.py", "locked\n");

function stream(delta, reason = "stop", extra = {}) {
  const event = {
    id: "fixture", object: "chat.completion.chunk", created: 1, model: config.model.id,
    choices: [{ index: 0, delta, finish_reason: reason }],
    usage: { prompt_tokens: 90, completion_tokens: 10, total_tokens: 100, cost: 0,
      prompt_tokens_details: { cached_tokens: 5 }, completion_tokens_details: { reasoning_tokens: 2 } },
    ...extra,
  };
  return new Response("data: " + JSON.stringify(event) + "\n\ndata: [DONE]\n\n",
    { headers: { "content-type": "text/event-stream" } });
}
const call = (name, args, model = config.model.id) => stream({ tool_calls: [{ index: 0, id: "c" + name, type: "function",
  function: { name, arguments: typeof args === "string" ? args : JSON.stringify(args) } }] }, "tool_calls", {model});
const done = () => stream({ content: "Updated." });

async function replay(responses, overrides = {}) {
  const bodies = [];
  const stats = await run({ ...config, ...overrides }, async (url, init) => {
    if (url.endsWith("/key")) {
      assert.equal(init.method, "GET");
      assert.equal(init.headers.Authorization, "Bearer " + config.key);
      return overrides.account ?? Response.json({data:{free_model_daily_requests: {remaining: 20}}});
    }
    if (url.endsWith("/endpoints/zdr")) {
      assert.equal(init.headers?.Authorization, undefined);
      if (overrides.feedStatus) return new Response("{}", {status: overrides.feedStatus});
      if (overrides.malformedFeed) return Response.json({data: [null]});
      return Response.json({data:[{
        tag: "decart/fp4", model_id: "z-ai/glm-5.3:free", safety_retention: overrides.unsafeAfter === bodies.length,
        supports_implicit_caching: false, status: 0, pricing: {prompt: "0", completion: "0"},
        ...overrides.endpoint,
        context_length: 1048576, max_completion_tokens: 943718,
        supported_parameters: ["tools", "max_tokens", "temperature", "top_p", "reasoning", "reasoning_effort"],
      }]});
    }
    bodies.push(JSON.parse(init.body));
    overrides.afterSend?.();
    return responses.shift();
  });
  assert.equal(JSON.stringify(stats).includes(config.key), false);
  assert.equal(JSON.stringify(stats).includes(config.task), false);
  return { stats, bodies };
}

try {
  for (const [account, error] of [
    [new Response("{}", {status: 401}), "authentication"],
    [Response.json({data: {free_model_daily_requests: {remaining: 0}}}), "daily_quota"],
    [Response.json({}), "quota_unavailable"],
    [Response.json({data: {}}), "quota_unavailable"],
  ]) {
    const result = await replay([], {account, db: "preflight.db"});
    assert.equal(result.stats.error, error);
    assert.equal(result.stats.requests, 0);
    assert.equal(result.bodies.length, 0);
  }
  const {stats, bodies} = await replay([
    call("read", {path: "a.py"}), call("edit", {path: "a.py", old: "1", new: "2"}),
    call("verify", {}), done(),
  ]);
  console.log(JSON.stringify(stats));
  assert.equal(stats.error, null);
  assert.equal(stats.verified, true);
  assert.equal(stats.tool_calls, 3);
  assert.equal(stats.requests, 4);
  assert.equal(stats.usage.input_tokens, 360);
  assert.equal(stats.usage.cached_input_tokens, 20);
  assert.equal(stats.usage.reasoning_tokens, 8);
  assert.equal(stats.usage.total_tokens, 400);
  assert.equal(stats.usage.cost_usd, 0);
  assert.equal(fs.readFileSync("report.txt", "utf8"), "Updated.\n");
  assert.equal(fs.readFileSync("a.py", "utf8"), "x = 2\n");
  for (const body of bodies) {
    assert.equal(body.model, config.model.id);
    assert.deepEqual(body.provider, {
      only: ["nvidia/nvfp4"], allow_fallbacks: false, require_parameters: true,
      data_collection: "deny", max_price: { prompt: "0", completion: "0", request: "0" },
    });
    assert.equal(body.usage.include, true);
    assert.equal(body.reasoning.enabled, false);
    assert.equal(body.max_tokens, 4096);
    assert.equal(JSON.stringify(body).includes(config.key), false);
  }
  const review = { owned: [], gate: null, report: "review.txt", db: "review.sqlite3" };
  for (const [response, failure] of [
    [call("write", '{"path":"new.py","text":"bad"'), "malformed_tool_call"],
    [call("write", {path: "new.py", text: "bad"}), "turn_limit"],
  ]) {
    const result = await replay([response], {...review, db: "malformed.db", owned: ["new.py"], turns: failure === "turn_limit" ? 1 : 2});
    assert.equal(result.stats.error, failure);
    assert.equal(fs.existsSync("new.py"), false);
  }
  const privateOptions = {
    ...review, private: true, approvalExpiry: new Date(Date.now() + 86400000).toISOString(),
    model: {id: "z-ai/glm-5.3:free", tag: "decart/fp4", effort: "low", reasoning: "effort",
      context: 1048576, max_output: 943718},
  };
  const privateResult = await replay([new Response("{}", {status: 503}), stream({content:"Done"}, "stop", {model:"z-ai/glm-5.3:free"})], {
    ...privateOptions, report: "private.txt",
  });
  assert.equal(privateResult.stats.error, null);
  assert.equal(privateResult.bodies.length, 2);
  for (const body of privateResult.bodies) {
    assert.equal(body.provider.zdr, true);
    assert.equal(body.provider.data_collection, "deny");
    assert.equal(body.provider.allow_fallbacks, false);
    assert.deepEqual(body.provider.only, ["decart/fp4"]);
    assert.deepEqual(body.provider.max_price, {prompt: "0", completion: "0", request: "0"});
  }
  for (const first of [
    call("read", {path: "a.py"}, "z-ai/glm-5.3:free"),
    new Response("{}", {status: 503}),
  ]) {
    const result = await replay([first, done()], {
      ...privateOptions, db: "privacy.db", unsafeAfter: 1, report: "denied.txt",
    });
    assert.equal(result.stats.error, "privacy_ineligible");
    assert.equal(result.stats.requests, 1);
    assert.equal(result.bodies.length, 1);
    assert.equal(fs.existsSync("denied.txt"), false);
  }
  for (const changes of [
    {malformedFeed: true}, {feedStatus: 503}, {feedStatus: 302}, {endpoint: {pricing: {prompt: "0", completion: "0.01"}}},
    {endpoint: {pricing: {prompt: "0", completion: "0", request: "1"}}},
    {endpoint: {pricing: {prompt: "0"}}}, {endpoint: {supports_implicit_caching: true}},
  ]) {
    const result = await replay([done()], {...privateOptions, ...changes});
    assert.equal(result.stats.error, "privacy_ineligible");
    assert.equal(result.stats.requests, 0);
  }
  const realNow = Date.now;
  let clock = realNow();
  try {
    Date.now = () => clock;
    const result = await replay([call("read", {path: "a.py"}, privateOptions.model.id), done()], {
      ...privateOptions, db: "expiry.db", approvalExpiry: new Date(clock + 1000).toISOString(),
      afterSend: () => { clock += 2000; },
    });
    assert.equal(result.stats.error, "privacy_ineligible");
    assert.equal(result.stats.requests, 1);
  } finally {
    Date.now = realNow;
  }
  const expired = await replay([done()], {...privateOptions, approvalExpiry: "2000-01-01"});
  assert.equal(expired.stats.error, "privacy_ineligible");
  assert.equal(expired.stats.requests, 0);
  const stale = await replay([new Response("{}", {status: 503}), stream({content: "partial"}, null)],
    {...review, db: "stale.db"});
  assert.equal(stale.stats.error, "incomplete_stream");
  assert.equal(stale.stats.http_status, undefined);
  const failed = await replay([done()], {...config, report: "failed.txt", gate: "false", db: "failed.db"});
  assert.equal(failed.stats.error, "verification_failed");
  assert.equal(failed.stats.verified, false);
  assert.equal(fs.existsSync("failed.txt"), false);
  const recovered = await replay([
    call("verify", {}), call("read", {path: "a.py"}),
    call("edit", {path: "a.py", old: "2", new: "3"}), call("verify", {}), done(),
  ], {gate: "python3 -c 'from a import x; assert x == 3'", report: "recovery.txt"});
  assert.equal(recovered.stats.verified, true);
  assert.equal(recovered.stats.verifications, 2);
  assert.equal(recovered.bodies[1].messages.at(-1).content, "Failed");
  assert.equal(recovered.bodies[4].messages.at(-1).content, "Passed");
  const cases = [
    [call("read", {path: "../x"}), "tool_error"],
    [call("write", {path: "locked.py", text: "bad"}), "tool_error"],
    [call("read", '{"path":"a.py"'), "malformed_tool_call"],
    [stream({content: ""}), "empty_completion"],
    [stream({content: "x"}, "length"), "output_limit"],
    [stream({content: "x"}, "stop", {model: "unexpected"}), "model_mismatch"],
    [stream({content: "fixture-only"}), "credential_in_output"],
    [stream({content: "x"}, null), "incomplete_stream"],
    [stream({content: "x"}, "stop", {usage: null}), "missing_usage"],
    [stream({content: "x"}, "stop", {usage: {prompt_tokens: 1, completion_tokens: 1, total_tokens: 2}}), "missing_usage"],
    [new Response((await done().text()).split("data: [DONE]")[0], {headers: {"content-type": "text/event-stream"}}), "incomplete_stream"],
    [stream({refusal: "no"}), "refusal"],
    [stream({ content: "x" }, "stop", {usage: {cost: 1}}), "unexpected_charge"],
    [new Response("{}", {status: 401}), "authentication"],
    [new Response("{}", {status: 404}), "no_eligible_endpoint"],
  ];
  for (const [response, error] of cases) {
    const result = await replay([response], review);
    assert.equal(result.stats.error, error);
    assert.equal(result.stats.requests, 1);
  }
  const zeroTools = await replay([done()], {...review, readable: [], report: "analysis.txt"});
  assert.equal(zeroTools.stats.error, null);
  assert.equal(zeroTools.bodies[0].tools, undefined);
  assert.equal((await replay([done()], {...review, context: 1024})).stats.error, "context_overflow");
  const interrupted = await replay([new Response("{}", {status: 503}), done()], {
    ...review, db: "cancel.db", report: "cancelled.txt",
    afterSend: () => setTimeout(() => process.emit("SIGTERM"), 50),
  });
  assert.equal(interrupted.stats.error, "cancelled");
  assert.equal(interrupted.stats.requests, 1);
  assert.equal(fs.existsSync("cancelled.txt"), false);
  const retry = await replay([new Response("{}", {status: 503}), done()], review);
  assert.equal(retry.stats.error, null);
  assert.equal(retry.stats.retries, 1);
  assert.deepEqual(retry.bodies[0], retry.bodies[1]);
  assert.deepEqual(retry.bodies[0].tools.map(t => t.function.name), ["read"]);
  const rateOptions = {...review, db: "rate.sqlite3"};
  const rate = await replay([new Response("{}", {status: 429, headers: {"retry-after": "30"}})], rateOptions);
  assert.equal(rate.stats.error, "rate_limited");
  assert.equal(rate.stats.retry_after_ms, 30000);
  assert.equal((await replay([done()], rateOptions)).stats.error, "cooldown");
  const other = spawnSync(process.execPath, ["--no-warnings", "--input-type=module", "-e", `
    import { Quota } from "${new URL("../../src/legion/worker/pi/quota.mjs", import.meta.url)}";
    const quota = new Quota("rate.sqlite3");
    try { quota.reserve(); } catch (error) { console.log(error.message); }
    quota.close();
  `], {encoding: "utf8", timeout: 5000});
  assert.equal(other.status, 0);
  assert.equal(other.stdout.trim(), "cooldown");
  assert.equal(fs.readFileSync("locked.py", "utf8"), "locked\n");
  let now = 100000000;
  const a = new Quota("limits.db", () => now);
  const b = new Quota("limits.db", () => now);
  const one = a.reserve();
  const two = b.reserve();
  assert.throws(() => a.reserve(), /concurrency_limit/);
  a.release(one);
  b.release(two);
  for (let i = 2; i < 50; i++) {
    if (i === 20) assert.throws(() => a.reserve(), /rate_limited/);
    if (i % 20 === 0) now += 61000;
    a.release(a.reserve());
  }
  assert.throws(() => b.reserve(), /daily_quota/);
  a.close();
  b.close();
} finally {
  process.chdir(os.tmpdir());
  fs.rmSync(dir, { recursive: true });
}
