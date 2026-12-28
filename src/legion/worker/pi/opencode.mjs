import fs from "node:fs";
import path from "node:path";
import { spawnSync } from "node:child_process";
import { instructions, tools, verify } from "./tools.mjs";

const models = new Set(["opencode/deepseek-v4.1-flash-free", "opencode/hy4-flash-free"]);
const deny = {action: "*", resource: "*", effect: "deny"};
const config = {
  agents: {legion: {mode: "primary", description: "Text only",
    system: "Follow the supplied repository instructions. Return only the requested result.",
    permissions: [deny]}},
  permissions: [deny],
  policies: [
    {action: "provider.use", resource: "*", effect: "deny"},
    {action: "provider.use", resource: "opencode", effect: "allow"},
    {action: "tool.use", resource: "*", effect: "deny"},
  ],
  compaction: {auto: false}, update: "disable", share: "disabled",
};

function invoke(options, input) {
  // The client gets a disposable home, no checkout and no inherited configuration.
  const directory = fs.mkdtempSync(path.join(path.dirname(options.report), "client-"));
  const file = path.join(directory, "opencode.json");
  try {
    fs.writeFileSync(file, JSON.stringify(config), {mode: 0o600});
    const args = [
      "--unshare-all", "--share-net", "--die-with-parent",
      "--ro-bind", "/usr", "/usr", "--symlink", "usr/lib", "/lib",
      "--symlink", "usr/lib64", "/lib64", "--symlink", "usr/bin", "/bin",
      "--proc", "/proc", "--dev", "/dev", "--tmpfs", "/tmp",
      "--ro-bind", options.opencode, "/opencode", "--ro-bind", file, "/tmp/.config/opencode/opencode.json",
      "--ro-bind", "/etc/resolv.conf", "/etc/resolv.conf",
      "--ro-bind-try", "/etc/ssl/certs", "/etc/ssl/certs",
      "--ro-bind-try", "/etc/pki/ca-trust", "/etc/pki/ca-trust",
      "--ro-bind-try", "/etc/pki/tls/certs", "/etc/pki/tls/certs",
      "--chdir", "/tmp", "/opencode",
    ];
    const env = {HOME: "/tmp", PATH: "/usr/bin", OPENCODE_DB: ":memory:"};
    const version = spawnSync("/usr/bin/bwrap", [...args, "--version"], {env, timeout: 10000});
    if (version.status !== 0 || version.stdout.toString().trim() !== "opencode v2.6.7") {
      throw Error("unsupported_opencode");
    }
    return spawnSync("/usr/bin/bwrap", [...args, "run", "--standalone", "--agent", "legion",
      "--model", options.model.id, "--title", "Legion", "--format", "json", "--log-level", "none"], {
      input, env: {...env, OPENCODE_API_KEY: options.key}, encoding: "utf8",
      maxBuffer: 512 * 1024, timeout: 90000, killSignal: "SIGKILL",
    });
  } finally {
    if (fs.existsSync(file)) fs.unlinkSync(file);
    fs.rmdirSync(directory);
  }
}

function result(output, stats) {
  if (output.error?.code === "ETIMEDOUT") throw Error("timeout");
  let session, message, content = "", finished = false;
  for (const line of output.stdout.trim().split("\n")) {
    const event = JSON.parse(line);
    if (event.type === "error") {
      const reason = String(event.error?.message ?? "");
      if (/429|rate.limit/i.test(reason)) throw Error("rate_limited");
      if (/401|unauthorized/i.test(reason)) throw Error("authentication");
      if (/model unavailable|provider.no-route/i.test(reason)) throw Error("no_eligible_endpoint");
      throw Error("opencode_failed");
    }
    if (finished || !event.sessionID || !event.part?.messageID) throw Error("incomplete_stream");
    if (event.type === "step_start" && !session) {
      session = event.sessionID;
      message = event.part.messageID;
      continue;
    }
    if (event.sessionID !== session || event.part.messageID !== message) throw Error("unexpected_session");
    if (event.type === "text" && typeof event.part.text === "string") {
      content += event.part.text;
    } else if (event.type === "step_finish" && event.part.reason === "stop") {
      const {tokens, cost} = event.part;
      if (cost !== 0) throw Error("unexpected_charge");
      if (![tokens?.input, tokens?.output].every(n => Number.isSafeInteger(n) && n >= 0)) {
        throw Error("missing_usage");
      }
      stats.usage = {input_tokens: tokens.input, output_tokens: tokens.output,
        cached_input_tokens: tokens.cache?.read, reasoning_tokens: tokens.reasoning, cost_usd: cost};
      finished = true;
    } else if (event.type !== "reasoning") throw Error("unexpected_event");
  }
  if (!finished || output.status !== 0 || !content.trim()) throw Error("incomplete_stream");
  return content.trim();
}

export async function runOpenCode(options, stats, quota, execute = invoke) {
  if (!models.has(options.model.id) || !path.isAbsolute(options.opencode)) throw Error("invalid_model");
  const available = tools(options, stats);
  const call = async (name, args) => {
    const tool = available.find(t => t.name === name);
    if (!tool) throw Error("tool_error");
    stats.tool_calls++;
    return (await tool.execute("local", args)).content[0].text;
  };
  const files = [];
  for (const file of options.readable) {
    if (options.owned.includes(file) && !fs.existsSync(file)) continue;
    files.push([file, await call("read", {path: file})]);
  }
  const format = options.gate
    ? 'Return JSON only with "report" (string) and "edits" (array). Each edit has "path", "old" (unique exact text), "new" (replacement). For a new owned file use "path" and "text".'
    : "Return the review as plain text.";
  const input = [instructions(options), options.task, format, JSON.stringify(files)].join("\n\n");
  if (input.includes(options.key)) throw Error("credential_in_input");
  if (Buffer.byteLength(input) > Math.min(65536, options.context - options.maxTokens)) throw Error("context_overflow");
  if (options.private && !(Date.parse(options.approvalExpiry) > Date.now())) throw Error("privacy_ineligible");
  stats.prompt = {
    method: "UTF-8 bytes / 4, rounded up, excluding OpenCode additions",
    first: Math.ceil(Buffer.byteLength(input) / 4),
  };
  const reservation = quota.reserve(0, options);
  let text;
  try {
    stats.requests++;
    text = result(execute(options, input), stats);
  } catch (error) {
    if (error.message === "rate_limited") {
      stats.rate_limits++;
      stats.retry_at_ms = quota.release(reservation, 60000, null, 429, "unknown");
    }
    throw error;
  } finally {
    if (!stats.rate_limits) quota.release(reservation);
  }
  if (text.includes(options.key)) throw Error("credential_in_output");
  if (options.gate) {
    const {report, edits} = JSON.parse(text);
    if (typeof report !== "string" || !report.trim() || !Array.isArray(edits) || edits.length > 128) {
      throw Error("invalid_result");
    }
    if (report.trim().startsWith("STATUS: CONFLICT")) {
      if (edits.length) throw Error("invalid_result");
      fs.writeFileSync(options.report, report.trim() + "\n", {flag: "wx", mode: 0o600});
      throw Error("task_conflict");
    }
    for (const edit of edits) {
      if (!edit || !Object.values(edit).every(v => typeof v === "string")) throw Error("invalid_result");
      const fields = Object.keys(edit).sort().join(",");
      if (fields === "path,text") await call("write", edit);
      else if (fields === "new,old,path") await call("edit", edit);
      else throw Error("invalid_result");
    }
    text = report.trim();
    if (text.includes(options.key)) throw Error("credential_in_output");
    stats.verified = verify(options.gate);
    if (!stats.verified) throw Error("verification_failed");
  }
  fs.writeFileSync(options.report, text + "\n", {flag: "wx", mode: 0o600});
}
