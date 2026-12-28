// Optional comparison against an installed, pinned coding-agent package.
// Uses the stock prompt builder and schemas, with a synthetic cwd and no personal resources.
import assert from "node:assert/strict";
import fs from "node:fs";
import os from "node:os";
import path from "node:path";
import { pathToFileURL } from "node:url";
import { run } from "../../src/legion/worker/pi/runner.mjs";

const root = path.resolve(process.argv[2]);
assert.equal(JSON.parse(fs.readFileSync(path.join(root, "package.json"))).version, "1.12.0");
const load = file => import(pathToFileURL(path.join(root, "dist/core", file)));
const {buildSystemPrompt} = await load("system-prompt.js");
const {createToolDefinition} = await load("tools/index.js");
const dir = fs.mkdtempSync(path.join(os.tmpdir(), "pi-overhead-"));
process.chdir(dir);
const model = {id: "nvidia/nemotron-3.5-lightning:free", effort: "low", reasoning: "disabled", tag: "nvidia/nvfp4"};
const task = "Set x to two.";
const instruction = "Keep locked.py intact.";
const names = ["read", "bash", "edit", "write"];
const defs = names.map(name => createToolDefinition(name, "/work"));
const stock = buildSystemPrompt({
  cwd: "/work", model: {id: model.id, name: model.id, provider: "openrouter"},
  contextFiles: [{path: "/work/AGENTS.md", content: instruction}], selectedTools: names,
  toolSnippets: Object.fromEntries(defs.map(t => [t.name, t.promptSnippet])),
  toolGuidelines: Object.fromEntries(defs.map(t => [t.name, t.promptGuidelines])),
});
const report = (name, body) => {
  const size = value => Buffer.byteLength(JSON.stringify(value));
  const sys = Buffer.byteLength(body.messages[0].content);
  const tools = size(body.tools);
  const input = size(body.messages) + tools;
  console.log(JSON.stringify({name, system_bytes: sys, tool_bytes: tools,
    input_bytes: input, estimated_tokens: Math.ceil(input/4)}));
};
try {
  fs.writeFileSync("AGENTS.md", instruction);
  fs.writeFileSync("a.py", "x = 1\n");
  const options = {model, task, key: "fixture-only", taskId: "measure", owned: ["a.py"],
    readable: ["a.py", "locked.py"], instructions: ["AGENTS.md"], gate: "true",
    context: 65536, maxTokens: 4096, turns: 1, db: "coord.sqlite3", report: "report.txt"};
  for (const [name, extra] of [["minimal", ""], ["selective", "\nVerify the gate and flag unresolved conflicts."]]) {
    await run({...options, task: task + extra}, async (url, init) => {
    if (url.endsWith("/key")) return Response.json({data: {}});
      const body = JSON.parse(init.body);
      if (name === "minimal") {
        report("stock_prompt_same_tools", {...body, messages: [{role: "system", content: stock}, body.messages[1]]});
        report("stock_prompt_stock_tools", {...body, messages: [{role: "system", content: stock}, body.messages[1]],
          tools: defs.map(t => ({type: "function", function: {name: t.name, description: t.description, parameters: t.parameters}}))});
      }
      report(name, body);
      return new Response("{}", {status: 401});
    });
  }
} finally {
  process.chdir(os.tmpdir());
  fs.rmSync(dir, {recursive: true});
}
