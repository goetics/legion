import { openrouterProvider } from "@earendil-works/pi-ai/providers/openrouter";
import { groqProvider } from "@earendil-works/pi-ai/providers/groq";
import "./runner.mjs";
import { Agent } from "@earendil-works/pi-agent-core";
import { DatabaseSync } from "node:sqlite";

const [major, minor] = process.versions.node.split(".").map(Number);
if (major < 22 || (major === 22 && minor < 19) || typeof Agent !== "function") process.exit(1);
new DatabaseSync(":memory:").close();
const catalog = {};
for (const [origin, provider] of [["openrouter", openrouterProvider()], ["groq", groqProvider()]]) {
  catalog[origin] = Object.fromEntries(provider.getModels().filter(model =>
    model.api === "openai-completions" && model.reasoning &&
    (origin === "groq" || Object.values(model.cost).every(price => price === 0))
  ).map(model => [model.id, [model.contextWindow, model.maxTokens]]));
}
console.log(JSON.stringify(catalog));
