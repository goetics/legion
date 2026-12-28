import { DatabaseSync } from "node:sqlite";
import { setTimeout as sleep } from "node:timers/promises";

const minute = 60000;
const day = 86400000;

// Reserve before each HTTP attempt, including retries. Crashed workers leave
// a bounded reservation. A single state directory represents one account.
export class Quota {
  constructor(file, now = Date.now) {
    this.now = now;
    this.db = new DatabaseSync(file);
    this.db.exec(`
      PRAGMA busy_timeout = 5000;
      CREATE TABLE IF NOT EXISTS pi_requests (
        started INTEGER NOT NULL, expires INTEGER NOT NULL, cooldown INTEGER NOT NULL DEFAULT 0
      );
    `);
  }

  reserve() {
    const now = this.now();
    this.db.exec("BEGIN IMMEDIATE");
    try {
      this.db.prepare("DELETE FROM pi_requests WHERE started < ? AND cooldown <= ?").run(now - day, now);
      const state = this.db.prepare(`
        SELECT count(*) AS daily, sum(started > ?) AS rpm,
          sum(expires > ?) AS active, max(cooldown) AS cooldown
        FROM pi_requests
      `).get(now - minute, now);
      if (state.cooldown > now) throw Error("cooldown");
      if (state.daily >= 50) throw Error("daily_quota");
      if (state.rpm >= 20) throw Error("rate_limited");
      if (state.active >= 2) throw Error("concurrency_limit");
      const row = this.db.prepare("INSERT INTO pi_requests(started, expires) VALUES (?, ?)").run(now, now + 120000);
      this.db.exec("COMMIT");
      return row.lastInsertRowid;
    } catch (error) {
      this.db.exec("ROLLBACK");
      throw error;
    }
  }

  release(id, delay = 0) {
    this.db.prepare("UPDATE pi_requests SET expires=0, cooldown=? WHERE rowid=?").run(this.now() + delay, id);
  }

  close() { this.db.close(); }
}

function retryAfter(value) {
  if (!value) return 0;
  const delay = /^\d+$/.test(value) ? Number(value) * 1000 : Date.parse(value) - Date.now();
  return Number.isFinite(delay) ? Math.max(0, delay) : day;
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

export function transport(options, stats, quota, send = fetch) {
  let reservation;
  const release = (delay = 0) => {
    if (reservation != null) quota.release(reservation, delay);
    reservation = undefined;
  };
  async function request(url, init) {
    if (String(url) !== "https://openrouter.ai/api/v1/chat/completions" || init.method !== "POST") {
      throw Error("invalid_endpoint");
    }
    for (let attempt = 0; ; attempt++) {
      if (init.signal?.aborted || stats.error === "cancelled") throw Error("cancelled");
      if (options.private) {
        const permitted = await verifyPrivateEndpoint(options, send, init.signal).catch(() => false);
        if (init.signal?.aborted || stats.error === "cancelled") throw Error("cancelled");
        if (!permitted) {
          stats.error = "privacy_ineligible";
          throw Error(stats.error);
        }
      }
      reservation = quota.reserve();
      stats.requests++;
      const response = await send(url, {
        ...init, redirect: "error", signal: AbortSignal.any([init.signal, AbortSignal.timeout(90000)].filter(Boolean)),
      });
      if (response.ok) {
        delete stats.http_status;
        return response;
      }
      const status = response.status;
      stats.http_status = status;
      const delay = retryAfter(response.headers.get("retry-after"));
      if (status === 429) {
        stats.rate_limits++;
        stats.retry_after_ms = delay || minute;
        release(stats.retry_after_ms);
        return response;
      }
      if (![502, 503, 504].includes(status) || attempt >= 2 || delay > 5000 || stats.requests >= options.turns) {
        release(delay || (status >= 500 ? 10000 : 0));
        return response;
      }
      release();
      await response.body?.cancel();
      await sleep(delay + 500 * 2 ** attempt + Math.random() * 250, undefined, { signal: init.signal });
      stats.retries++;
    }
  }
  return { request, release };
}
