// Synthetic HTTP boundary for the complete Legion worker subprocess.
import fs from "node:fs";
import { run } from "../../src/legion/worker/pi/runner.mjs";

const options = JSON.parse(fs.readFileSync(0, "utf8"));
const calls = [
  { name: "read", arguments: { path: "a.py" } },
  { name: "edit", arguments: { path: "a.py", old: "x = 1", new: "x = 2" } },
];
const stats = await run(options, async (_url, init) => {
  const body = JSON.parse(init.body);
  if (body.model !== options.model.id || !body.messages[0].content.includes("Avoid changing tests.")) {
    throw Error("bad request");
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
