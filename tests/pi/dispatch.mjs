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
const stats = await run(options, async (url, init) => {
  if (url.endsWith("/key")) return Response.json({data: {}});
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
  if (options.private && (body.provider.zdr !== true || body.provider.data_collection !== "deny" ||
      body.provider.allow_fallbacks !== false || body.provider.only[0] !== options.model.tag)) {
    throw Error("privacy policy failed");
  }
  const call = calls.shift();
  const delta = call ? {tool_calls: [{index: 0, id: call.name, type: "function",
    function: {name: call.name, arguments: JSON.stringify(call.arguments)}}]} : {content: "Fixed."};
  const response = {
    id: "fixture", created: 1, model: options.model.id,
    choices: [{ index: 0, delta, finish_reason: call ? "tool_calls" : "stop" }],
    usage: {prompt_tokens: 100, completion_tokens: 10, total_tokens: 110, cost: 0},
  };
  return new Response("data: " + JSON.stringify(response) + "\n\ndata: [DONE]\n\n",
    {headers: {"content-type": "text/event-stream"}});
});
console.log(JSON.stringify(stats));
process.exitCode = stats.error ? 1 : 0;
