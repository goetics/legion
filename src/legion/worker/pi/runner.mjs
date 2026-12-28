import fs from "node:fs";
import { fileURLToPath } from "node:url";
import { Agent } from "@earendil-works/pi-agent-core";
import { groqProvider } from "@earendil-works/pi-ai/providers/groq";
import { openrouterProvider } from "@earendil-works/pi-ai/providers/openrouter";
import { instructions, tools, verify } from "./tools.mjs";
import { runOpenCode } from "./opencode.mjs";
import { Quota, transport, retryAfter } from "./quota.mjs";

const bytes = value => Buffer.byteLength(JSON.stringify(value));
const estimate = value => Math.ceil(value / 4);
const errors = {
  400: "unsupported_config", 401: "authentication", 402: "quota_exhausted",
  403: "forbidden", 404: "no_eligible_endpoint", 408: "timeout", 413: "context_overflow",
  429: "rate_limited", 502: "unavailable", 503: "unavailable", 504: "timeout",
};

function usage(raw, stats) {
  const values = {
    input_tokens: raw.prompt_tokens, output_tokens: raw.completion_tokens,
    total_tokens: raw.total_tokens,
    cached_input_tokens: raw.prompt_tokens_details?.cached_tokens,
    reasoning_tokens: raw.completion_tokens_details?.reasoning_tokens ?? raw.reasoning_tokens,
    cost_usd: raw.cost,
  };
  for (const [name, value] of Object.entries(values)) {
    if (!Number.isFinite(value) || value < 0 || (name !== "cost_usd" && !Number.isSafeInteger(value))) {
      stats.usage[name] = null;
    } else if (stats.usage[name] !== null) {
      stats.usage[name] = (stats.usage[name] ?? 0) + value;
    }
  }
  if (raw.cost > 0 || raw.is_byok || raw.cost_details?.upstream_inference_cost > 0) {
    throw Error("unexpected_charge");
  }
  if (raw.cost !== 0 || ![raw.prompt_tokens, raw.completion_tokens, raw.total_tokens].every(
    count => Number.isSafeInteger(count) && count > 0
  ) || raw.total_tokens !== raw.prompt_tokens + raw.completion_tokens) throw Error("missing_usage");

}

function payload(options, stats, system, context, params) {
  const groq = options.model.provider === "groq";
  if (params.model !== options.model.id || params.model.includes("~") || (!groq && !params.model.endsWith(":free"))) {
    throw Error("invalid_model");
  }
  const body = groq ? {
    ...params, max_tokens: undefined, max_completion_tokens: Math.min(1024, options.maxTokens),
    reasoning_effort: options.model.effort, stream_options: {include_usage: true},
  } : {
    ...params, max_completion_tokens: undefined, max_tokens: options.maxTokens,
    provider: {
      only: [options.model.tag], allow_fallbacks: false, require_parameters: true,
      data_collection: "deny", max_price: { prompt: "0", completion: "0", request: "0" },
      ...(options.private ? { zdr: true } : {}),
    },
    usage: { include: true },
    temperature: 1, top_p: 0.95,
    reasoning: options.model.reasoning === "effort"
      ? { effort: options.model.effort } : { enabled: options.model.reasoning === "enabled" },
  };
  const inputBytes = bytes(body.messages) + bytes(body.tools ?? []);
  if (JSON.stringify(body).includes(options.key)) throw Error("credential_in_input");
  if (groq && bytes(body) + body.max_completion_tokens > 8000) throw Error("context_overflow");
  if (inputBytes + options.maxTokens > options.context || stats.requests >= options.turns) {
    throw Error(stats.requests >= options.turns ? "turn_limit" : "context_overflow");
  }
  if (!stats.prompt) {
    stats.prompt = {
      method: "UTF-8 bytes / 4, rounded up", system: estimate(Buffer.byteLength(system)),
      instructions: estimate(Buffer.byteLength(context)), tools: estimate(bytes(body.tools ?? [])),
      task: estimate(Buffer.byteLength(options.task)), skills: 0, extensions: 0, environment: 0,
      first: estimate(inputBytes), growth: [],
    };
  }
  stats.prompt.growth.push(estimate(inputBytes) - stats.prompt.first);
  return body;
}

export async function run(options, send = fetch, executeClient) {
  const origin = options.model.provider ?? "openrouter";
  const stats = {
    runner: "pi-runner", provider: origin, model: options.model.id, endpoint: options.model.tag,
    dispatch_id: options.dispatchId, task_id: options.taskId, requests: 0, retries: 0, rate_limits: 0, tool_calls: 0, tool_errors: 0,
    verifications: 0, verified: null, error: null, usage: {}, first_token_ms: null, input_by_turn: [],
  };
  const start = performance.now();
  if (origin === "opencode") {
    const quota = new Quota(options.db, Date.now, origin);
    try {
      await runOpenCode(options, stats, quota, executeClient);
    } catch (error) {
      const codes = ["authentication", "no_eligible_endpoint", "task_conflict", "unsupported_opencode", "invalid_model", "opencode_failed", "timeout",
        "incomplete_stream", "unexpected_session", "unexpected_charge", "missing_usage",
        "unexpected_event", "tool_error", "credential_in_input", "credential_in_output",
        "context_overflow", "privacy_ineligible", "invalid_result", "verification_failed",
        "daily_quota", "rate_limited", "cooldown", "concurrency_limit"];
      stats.error = codes.includes(error.message) ? error.message : "opencode_failed";
    } finally {
      quota.close();
      stats.duration_ms = Math.round(performance.now() - start);
    }
    return stats;
  }
  const groq = origin === "groq";
  const provider = groq ? groqProvider() : openrouterProvider();
  const model = provider.getModels().find(m => m.id === options.model.id);
  if (!model || model.api !== "openai-completions" || !["openrouter", "groq"].includes(origin) ||
      (groq ? model.id !== "qwen/qwen3.8-27b" : Object.values(model.cost).some(v => v !== 0))) {
    return { ...stats, error: "invalid_model" };
  }
  const quota = new Quota(options.db, Date.now, origin);
  const io = transport(options, stats, quota, send);
  let agent;
  const cancel = () => {
    stats.error = "cancelled";
    agent?.abort();
  };
  process.once("SIGTERM", cancel);
  process.once("SIGINT", cancel);
  let finalText;
  let raw;
  let partial;
  let invalid;
  let identity;
  let finished;
  const fail = code => { stats.error ??= code; };
  try {
    const url = groq ? "https://api.groq.com/openai/v1/models" : "https://openrouter.ai/api/v1/key";
    const response = await send(url, {
      method: "GET",
      headers: { Authorization: "Bearer " + options.key }, redirect: "error", signal: AbortSignal.timeout(8000),
    });
    if (!response.ok) {
      stats.http_status = response.status;
      if ([429, 402].includes(response.status)) {
        stats.limit_scope = "account";
        stats.retry_after_ms = retryAfter(response.headers.get("retry-after")) || (response.status === 429 ? 60000 : 86400000);
        stats.retry_at_ms = quota.holdAccount(stats.retry_after_ms);
      }
      fail(errors[response.status] ?? "quota_unavailable");
      return stats;
    }
    const account = (await response.json()).data;
    if (groq && (!Array.isArray(account) || !account.some(m => m?.id === model.id && m.active === true))) {
      fail("no_eligible_endpoint");
      return stats;
    }
    if (!groq && (!account || typeof account !== "object" || Array.isArray(account))) {
      fail("quota_unavailable");
      return stats;
    }
    const daily = groq ? undefined : account.free_model_daily_requests;
    if (!groq && !Number.isSafeInteger(daily?.remaining)) {
      fail("quota_unavailable");
      return stats;
    }
    if (Number.isSafeInteger(daily?.remaining)) {
      stats.daily_remaining = daily.remaining;
      if (daily.remaining <= 0) {
        stats.limit_scope = "account";
        stats.retry_at_ms = quota.holdAccount(86400000);
        fail("daily_quota");
        return stats;
      }
      options.turns = Math.min(options.turns, daily.remaining);
    }
    if (options.candidate) stats.inspected = [];
    const context = instructions(options);
    const system = "Follow repository instructions. Verify changes and report unresolved issues.";
    const extra = options.readable.filter(file => !options.owned.includes(file));
    const files = extra.length ? "\nOther readable files: " + extra.join(", ") : "";
    if (stats.error) return stats;
    agent = new Agent({
      initialState: {
        model: { ...model, contextWindow: options.context, maxTokens: options.maxTokens },
        tools: tools(options, stats),
        systemPrompt: [system, context].filter(Boolean).join("\n\n"),
      },
      toolExecution: "sequential",
      identity: { attribution: null },
      streamFn: (selected, transcript, settings) => {
        raw = undefined;
        identity = false;
        finished = false;
        partial = new Map();
        invalid = false;
        return provider.streamSimple(selected, transcript, {
          ...settings, apiKey: options.key, maxTokens: options.maxTokens, maxRetries: 0,
          cacheRetention: "none", fetch: io.request,
          onPayload: params => {
            try {
              return payload(options, stats, system, context, params);
            } catch (error) {
              fail(error.message);
              throw error;
            }
          },
          onProviderStreamEvent: chunk => {
            if (chunk.model && chunk.model !== options.model.id) fail("model_mismatch");
            if (chunk.model === options.model.id) identity = true;
            if (chunk.choices?.[0]?.finish_reason) finished = true;
            if (chunk.error) fail("incomplete_stream");
            if (chunk.usage) {
              if (chunk.usage.cost > 0 || chunk.usage.is_byok || chunk.usage.cost_details?.upstream_inference_cost > 0) {
                fail("unexpected_charge");
              }
              raw = chunk.usage;
            }
            const delta = chunk.choices?.[0]?.delta;
            if (delta?.refusal) fail("refusal");
            if (delta?.content || delta?.reasoning || delta?.reasoning_content || delta?.tool_calls) {
              stats.first_token_ms ??= Math.round(performance.now() - start);
            }
            for (const call of delta?.tool_calls ?? []) {
              const args = (partial.get(call.index) ?? "") + (call.function?.arguments ?? "");
              partial.set(call.index, args);
            }
          },
        });
      },
    });
    agent.subscribe(event => {
      if (event.type === "tool_execution_start") stats.tool_calls++;
      if (event.type === "tool_execution_end" && event.isError) {
        stats.tool_errors++;
        fail("tool_error");
        agent.abort();
      }
      if (event.type !== "message_end" || event.message.role !== "assistant") return;
      const message = event.message;
      if (raw) {
        stats.input_by_turn.push(raw.prompt_tokens ?? null);
        try { usage(raw, stats); } catch (error) { fail(error.message); }
      }
      if (message.stopReason === "error") {
        const text = message.errorMessage ?? "";
        if (/context.length|context.window|too many tokens/i.test(text)) fail("context_overflow");
        else if (/content_filter|refusal/i.test(text)) fail("refusal");
        else if (/timeout|timed out/i.test(text)) fail("timeout");
        else if (/cooldown|daily_quota|rate_limited|concurrency_limit/.test(text)) {
          fail(text.match(/cooldown|daily_quota|rate_limited|concurrency_limit/)[0]);
        } else fail(errors[stats.http_status] ?? (stats.http_status >= 500 ? "unavailable" : "incomplete_stream"));
      } else if (message.stopReason === "length") fail("output_limit");
      else if (message.stopReason === "aborted") fail("cancelled");
      else if (!identity) fail("model_mismatch");
      else if (!finished || !stats.complete_stream) fail("incomplete_stream");
      else if (!raw) fail("missing_usage");
      if (message.stopReason === "toolUse") {
        for (const args of partial.values()) {
          try { JSON.parse(args); } catch { invalid = true; }
        }
        if (invalid || !partial.size) fail("malformed_tool_call");
        if (stats.requests >= options.turns) fail("turn_limit");
      } else if (message.stopReason === "stop") {
        finalText = message.content.filter(c => c.type === "text").map(c => c.text).join("").trim();
        if (!finalText) fail("empty_completion");
        if (finalText.startsWith("STATUS: CONFLICT")) fail("task_conflict");
        if (finalText?.includes(options.key)) fail("credential_in_output");
      }
      io.release(0, null, 200);
      if (stats.error) agent.abort();
    });
    await agent.prompt(options.task + files);
    if (!finalText) fail("missing_result");
    if (options.candidate && JSON.stringify(stats.inspected) !== JSON.stringify(options.candidate.read)) {
      fail("incomplete_review");
    }
    if (!stats.error && options.gate) {
      stats.verified = verify(options.gate);
      if (!stats.verified) fail("verification_failed");
    }
    if (finalText && !finalText.includes(options.key) && (!stats.error || stats.error === "task_conflict")) {
      fs.writeFileSync(options.report, finalText + "\n", { flag: "wx", mode: 0o600 });
    }
  } catch (error) {
    fail(error.name === "TimeoutError" ? "timeout" : "runner_error");
  } finally {
    process.off("SIGTERM", cancel);
    process.off("SIGINT", cancel);
    io.release();
    quota.close();
    stats.duration_ms = Math.round(performance.now() - start);
  }
  return stats;
}

if (process.argv[1] === fileURLToPath(import.meta.url)) {
  try {
    const options = JSON.parse(fs.readFileSync(0, "utf8"));
    const stats = await run(options);
    process.stdout.write(JSON.stringify(stats) + "\n");
    process.exitCode = stats.error ? 1 : 0;
  } catch {
    process.exitCode = 1;
  }
}
