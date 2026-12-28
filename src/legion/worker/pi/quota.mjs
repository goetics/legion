import { randomUUID } from "node:crypto";
import { DatabaseSync } from "node:sqlite";
import { setTimeout as sleep } from "node:timers/promises";

const minute = 60000;
const day = 86400000;

// Reserve before each HTTP attempt, including retries. Crashed workers leave
// a bounded reservation. A single state directory represents one account.
export class Quota {
  constructor(file, now = Date.now, provider = "openrouter") {
    this.groq = provider === "groq";
    this.provider = provider;
    this.now = now;
    this.db = new DatabaseSync(file);
    this.db.exec(`
      PRAGMA busy_timeout = 5000;
      CREATE TABLE IF NOT EXISTS pi_requests (
        started INTEGER NOT NULL, expires INTEGER NOT NULL, cooldown INTEGER NOT NULL DEFAULT 0
      );
    `);
    this.db.exec("BEGIN IMMEDIATE");
    try {
      const columns = this.db.prepare("PRAGMA table_info(pi_requests)").all();
      if (!columns.some(c => c.name === "scope")) this.db.exec("ALTER TABLE pi_requests ADD COLUMN scope TEXT");
      if (!columns.some(c => c.name === "request_id")) this.db.exec("ALTER TABLE pi_requests ADD COLUMN request_id TEXT");
      this.db.exec(`CREATE TABLE IF NOT EXISTS pi_log (
        id TEXT PRIMARY KEY, dispatch TEXT, origin TEXT, model TEXT, endpoint TEXT,
        started INTEGER, finished INTEGER, status INTEGER, classification TEXT, retry_at INTEGER
      )`);
      this.db.exec("COMMIT");
    } catch (error) {
      this.db.exec("ROLLBACK");
      throw error;
    }
    if (this.groq) this.db.exec("CREATE TABLE IF NOT EXISTS groq_tokens (started INTEGER, tokens INTEGER)");
  }

  holdAccount(delay) {
    const now = this.now();
    this.db.prepare("INSERT INTO pi_requests(started, expires, cooldown) VALUES (?,0,?)")
      .run(now - day - 1, now + delay);
    return now + delay;
  }

  reserve(tokens = 0, options = {}) {
    const now = this.now();
    this.db.exec("BEGIN IMMEDIATE");
    try {
      this.db.prepare("DELETE FROM pi_requests WHERE started < ? AND cooldown <= ?").run(now - day, now);
      const state = this.db.prepare(`
        SELECT sum(started > ?) AS daily, sum(started > ?) AS rpm,
          sum(expires > ?) AS active, max(CASE WHEN scope IS NULL OR scope=? THEN cooldown END) AS cooldown,
          min(CASE WHEN started > ? THEN started END) AS oldest, min(CASE WHEN started > ? THEN started END) AS oldest_minute,
          min(CASE WHEN expires > ? THEN expires END) AS earliest_finish
        FROM pi_requests
      `).get(now - day, now - minute, now, endpoint(options), now - day, now - minute, now);
      const defer = (code, until) => { throw Object.assign(Error(code), {retryAt: until}); };
      if (state.cooldown > now) defer("cooldown", state.cooldown);
      if (state.daily >= (this.groq ? 100 : 50)) defer("daily_quota", state.oldest + day);
      if (state.rpm >= (this.groq ? 10 : 20)) defer("rate_limited", state.oldest_minute + minute);
      if (this.groq) {
        this.db.prepare("DELETE FROM groq_tokens WHERE started < ?").run(now - day);
        const used = this.db.prepare("SELECT sum(tokens) AS daily, sum(CASE WHEN started > ? THEN tokens END) AS minute FROM groq_tokens").get(now - minute);
        if (used.daily + tokens > 200000) defer("daily_quota", state.oldest + day);
        if (used.minute + tokens > 8000) defer("rate_limited", state.oldest_minute + minute);
        this.db.prepare("INSERT INTO groq_tokens VALUES (?, ?)").run(now, tokens);
      }
      if (state.active >= 2) defer("concurrency_limit", state.earliest_finish);
      const id = randomUUID();
      this.db.prepare("INSERT INTO pi_log(id, dispatch, origin, model, endpoint, started) VALUES (?, ?, ?, ?, ?, ?)")
        .run(id, options.dispatchId ?? null, this.provider, options.model?.id ?? null, options.model?.tag ?? null, now);
      const row = this.db.prepare("INSERT INTO pi_requests(started, expires, request_id) VALUES (?, ?, ?)")
        .run(now, now + 120000, id);
      this.db.exec("COMMIT");
      return row.lastInsertRowid;
    } catch (error) {
      this.db.exec("ROLLBACK");
      throw error;
    }
  }

  release(id, delay = 0, scope = null, status = null, classification = "finished") {
    const now = this.now();
    const until = delay ? now + delay : 0;
    this.db.exec("BEGIN IMMEDIATE");
    try {
      this.db.prepare("UPDATE pi_requests SET expires=0, cooldown=?, scope=? WHERE rowid=?").run(until, scope, id);
      this.db.prepare(`UPDATE pi_log SET finished=?, status=?, classification=?, retry_at=?
        WHERE id=(SELECT request_id FROM pi_requests WHERE rowid=?)`).run(now, status, classification, until, id);
      this.db.exec("COMMIT");
    } catch (error) {
      this.db.exec("ROLLBACK");
      throw error;
    }
    return until;
  }

  close() { this.db.close(); }
}

function endpoint(options) {
  return options.model ? options.model.id + "@" + options.model.tag : null;
}

export function retryAfter(value, now = Date.now()) {
  if (!value) return 0;
  if (/^\d+$/.test(value)) {
    const delay = Number(value) * 1000;
    return Number.isSafeInteger(now + delay) ? delay : Number.MAX_SAFE_INTEGER - now;
  }
  if (!/^[A-Z][a-z]{2}, \d{2} [A-Z][a-z]{2} \d{4} \d{2}:\d{2}:\d{2} GMT$/.test(value)) return day;
  const date = new Date(value);
  return date.toUTCString() === value ? Math.max(0, date.getTime() - now) : day;
}

async function classify(response, options) {
  // Only explicit machine-readable evidence narrows a hold. Never log upstream text.
  let error;
  try {
    const reader = response.body.getReader();
    const chunks = [];
    let count = 0;
    for (;;) {
      const part = await reader.read();
      if (part.done) break;
      count += part.value.length;
      if (count > 8192) {
        await reader.cancel();
        return "unknown";
      }
      chunks.push(part.value);
    }
    error = JSON.parse(Buffer.concat(chunks)).error;
  } catch {
    return "unknown";
  }
  if (["account_rate_limit", "daily_quota_exceeded", "insufficient_quota"].includes(error?.code)) return "account";
  if (error?.code === "endpoint_overloaded" && error.metadata?.endpoint === options.model.tag &&
      error.metadata?.model === options.model.id) return "endpoint";
  return "unknown";
}

async function verifyPrivateEndpoint(options, send, signal) {
  const model = options.model;
  if (!(Date.parse(options.approvalExpiry) > Date.now())) return false;
  const response = await send("https://openrouter.ai/api/v1/endpoints/zdr", {
    method: "GET", redirect: "error", signal: AbortSignal.any([signal, AbortSignal.timeout(8000)].filter(Boolean)),
  });
  if (!response.ok) return false;
  const {data} = await response.json();
  return Array.isArray(data) && data.every(row => row && typeof row === "object" && !Array.isArray(row)) && data.some(row =>
    row.model_id === model.id && row.tag === model.tag && row.status === 0 &&
    row.safety_retention === false && row.supports_implicit_caching === false &&
    Number.isSafeInteger(row.context_length) && row.context_length >= model.context &&
    Number.isSafeInteger(row.max_completion_tokens) && row.max_completion_tokens >= model.max_output &&
    Array.isArray(row.supported_parameters) &&
    ["tools", "max_tokens", "temperature", "top_p", "reasoning", "reasoning_effort"]
      .every(field => row.supported_parameters.includes(field)) &&
    row.pricing?.prompt != null && row.pricing?.completion != null &&
    Object.values(row.pricing).every(value => ["0", "0.0"].includes(String(value)))
  );
}

export function transport(options, stats, quota, send = fetch, pause = sleep) {
  let reservation;
  const release = (delay = 0, scope = null, status = null, reason = stats.error ?? "complete") => {
    const until = reservation == null ? 0 : quota.release(reservation, delay, scope, status, reason);
    reservation = undefined;
    return until;
  };
  async function request(url, init) {
    const groq = options.model.provider === "groq";
    const expected = groq ? "https://api.groq.com/openai/v1/chat/completions" : "https://openrouter.ai/api/v1/chat/completions";
    if (String(url) !== expected || init.method !== "POST") {
      throw Error("invalid_endpoint");
    }
    for (let attempt = 0; ; attempt++) {
      if (init.signal?.aborted || stats.error === "cancelled") throw Error("cancelled");
      if (Date.now() >= (options.deadline ?? Infinity) || stats.requests >= options.turns) {
        stats.error = stats.requests >= options.turns ? "turn_limit" : "timeout";
        throw Error(stats.error);
      }
      if (options.private) {
        const permitted = groq ? Date.parse(options.approvalExpiry) > Date.now()
          : await verifyPrivateEndpoint(options, send, init.signal).catch(() => false);
        if (init.signal?.aborted || stats.error === "cancelled") throw Error("cancelled");
        if (!permitted) {
          stats.error = "privacy_ineligible";
          throw Error(stats.error);
        }
      }
      if (Date.now() >= (options.deadline ?? Infinity)) {
        stats.error = "timeout";
        throw Error(stats.error);
      }
      const tokens = groq ? Buffer.byteLength(init.body) + JSON.parse(init.body).max_completion_tokens : 0;
      try {
        reservation = quota.reserve(tokens, options);
      } catch (error) {
        if (error.retryAt) {
          stats.retry_at_ms = error.retryAt;
          stats.limit_scope = "local";
          stats.error = error.message;
        }
        throw error;
      }
      stats.requests++;
      const response = await send(url, {
        ...init, redirect: "error", signal: AbortSignal.any([init.signal, AbortSignal.timeout(90000)].filter(Boolean)),
      });
      if (response.ok) {
        delete stats.http_status;
        delete stats.retry_at_ms;
        stats.complete_stream = false;
        let suffix = "";
        const stream = response.body.pipeThrough(new TransformStream({
          transform(chunk, controller) {
            suffix = (suffix + Buffer.from(chunk).toString("latin1")).slice(-64);
            controller.enqueue(chunk);
          },
          flush() { stats.complete_stream = /(?:^|\n)data: *\[DONE\]\r?\n\r?\n$/.test(suffix); },
        }));
        return new Response(stream, {status: response.status, headers: response.headers});
      }
      const status = response.status;
      stats.http_status = status;
      const delay = retryAfter(response.headers.get("retry-after"));
      const limited = status === 429;
      const transient = [502, 503, 504].includes(status);
      const classification = limited ? await classify(response, options)
        : status === 402 ? "account" : transient ? "endpoint" : "http_error";
      const wait = delay || (limited ? minute : status === 402 ? day : transient ? 10000 : 0);
      const scope = classification === "endpoint" ? endpoint(options) : null;
      if (limited) {
        stats.rate_limits++;
        stats.retry_after_ms = wait;
        stats.limit_scope = classification;
      }
      if (status === 402) stats.limit_scope = "account";
      const jitter = limited ? 0 : 500 * 2 ** attempt + Math.random() * 250;
      const canRetry = (transient || (limited && classification === "endpoint" && delay > 0)) && attempt < 2 &&
        delay <= 5000 && stats.requests < options.turns && Date.now() + delay + jitter < (options.deadline ?? Infinity);
      const hold = limited || !canRetry ? wait : delay;
      const retryAt = release(hold, scope, status, classification);
      if (hold) stats.retry_at_ms = retryAt;
      if (!limited) await response.body?.cancel();
      if (!canRetry) return new Response("{}", {status});
      await pause(delay + jitter, undefined, { signal: init.signal });
      stats.retries++;
    }
  }
  return { request, release };
}
