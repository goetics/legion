// Synthetic HTTP boundary for the complete Legion worker subprocess.
import fs from "node:fs";
import childProcess from "node:child_process";
import { syncBuiltinESMExports } from "node:module";
import { run } from "../../src/legion/worker/pi/runner.mjs";

const options = JSON.parse(fs.readFileSync(0, "utf8"));
if (options.taskId === "gate") {
  // Keep the synchronous gate active while the parent forwards the signal.
  childProcess.spawnSync = () => {
    fs.writeFileSync("ready", String(process.pid));
    Atomics.wait(new Int32Array(new SharedArrayBuffer(4)), 0, 0, 300);
    return {status: 0};
  };
  syncBuiltinESMExports();
}
const calls = [
  { name: "read", arguments: { path: "a.py" } },
  { name: "edit", arguments: { path: "a.py", old: "x = 1", new: "x = 2" } },
];
if (options.candidate) calls.splice(1);
const stats = await run(options, async (url, init) => {
  if (options.model.provider === "groq") {
    if (url === "https://api.groq.com/openai/v1/models") {
      return Response.json({data: [{id: options.model.id, active: true}]});
    }
    if (url !== "https://api.groq.com/openai/v1/chat/completions" || init.redirect !== "error") {
      throw Error("unexpected endpoint");
    }
    const request = JSON.parse(init.body);
    if (request.provider || request.model !== "qwen/qwen3.8-27b" || request.max_completion_tokens > 1024 ||
        request.reasoning_effort !== "low" || request.stream_options?.include_usage !== true) {
      throw Error("invalid Groq request");
    }
  }
  if (url.endsWith("/key")) return Response.json({data: {free_model_daily_requests: {remaining: 1000}}});
  if (url.endsWith("/endpoints/zdr")) {
    if (init.headers?.Authorization || init.body) throw Error("metadata disclosure");
    return Response.json({data: [{
      model_id: options.model.id, tag: options.model.tag, status: 0,
      supports_implicit_caching: false, safety_retention: false,
      pricing: {prompt: "0", completion: "0"},
      context_length: options.model.context, max_completion_tokens: options.model.max_output,
      supported_parameters: ["tools", "max_tokens", "reasoning", "temperature", "top_p", "reasoning_effort"],
    }]});
  }
  if (options.taskId === "request") {
    fs.appendFileSync("requests", "one\n");
    fs.writeFileSync("ready", String(process.pid));
    await new Promise(resolve => setTimeout(resolve, 1000));
    return new Response("{}", {status: 503});
  }
  const body = JSON.parse(init.body);
  if (body.model !== options.model.id || !body.messages[0].content.includes("Avoid changing tests.")) {
    throw Error("bad request");
  }
  if (options.model.provider === "openrouter" && options.private && (body.provider.zdr !== true || body.provider.data_collection !== "deny" ||
      body.provider.allow_fallbacks !== false || body.provider.only[0] !== options.model.tag)) {
    throw Error("privacy policy failed");
  }
  if (options.taskId === "limited") {
    return new Response(JSON.stringify({error: {code: 429, message: "fixture-only"}}),
      {status: 429, headers: {"retry-after": "5"}});
  }
  const call = calls.shift();
  const review = {
    verdict: "APPROVE", limitations: "One assignment only.",
    evidence: [{path: "a.py", line: 1, observation: "The value is initialized to one."}], findings: [],
  };
  if (options.taskId === "invalid") review.evidence = [];
  const content = options.candidate ? JSON.stringify(review) : "Fixed.";
  const delta = call ? {tool_calls: [{index: 0, id: call.name, type: "function",
    function: {name: call.name, arguments: JSON.stringify(call.arguments)}}]} : {content};
  const response = {
    id: "fixture", created: 1, model: options.model.id,
    choices: [{ index: 0, delta, finish_reason: call ? "tool_calls" : "stop" }],
    usage: {prompt_tokens: 100, completion_tokens: 10, total_tokens: 110, cost: 0},
  };
  return new Response("data: " + JSON.stringify(response) + "\n\ndata: [DONE]\n\n",
    {headers: {"content-type": "text/event-stream"}});
}, (opts, input) => {
  if (!input.includes("Avoid changing tests.") || !input.includes("x = 1") ||
      input.includes(opts.key) || !opts.model.id.endsWith("-free")) throw Error("invalid input");
  const events = [
    ["step_start", {}],
    ["text", {text: JSON.stringify({report: "Fixed.", edits: [{path: "a.py", old: "x = 1", new: "x = 2"}]})}],
    ["step_finish", {reason: "stop", cost: 0, tokens: {input: 300, output: 30}}],
  ];
  return {status: 0, stdout: events.map(([type, part]) =>
    JSON.stringify({type, sessionID: "fixture", part: {messageID: "msg", ...part}})).join("\n")};
});
console.log(JSON.stringify(stats));
process.exitCode = stats.error ? 1 : 0;
