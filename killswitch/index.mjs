import http from "node:http";
import { fileURLToPath } from "node:url";

export const PUBLIC_MEMBERS = new Set(["allUsers", "allAuthenticatedUsers"]);

const MAX_BODY_BYTES = 262144;
const MAX_ETAG_RETRIES = 3;

function parseServices(raw) {
  return String(raw || "")
    .split(/[,;|\s]+/)
    .map((s) => s.trim())
    .filter(Boolean);
}

function loadConfig(env = process.env) {
  const port = Number(env.PORT || 8080);
  const thresholdAmount = Number(env.THRESHOLD_AMOUNT ?? 500);
  return {
    port: Number.isFinite(port) && port > 0 ? port : 8080,
    projectId: env.PROJECT_ID || "opendodgeball-stats",
    region: env.REGION || "europe-north1",
    videoBucket: env.VIDEO_BUCKET || "opendodgeball-stats-videos",
    services: parseServices(env.CLOUD_RUN_SERVICES || "dodgeball-stats|dodgeball-stats-v2"),
    thresholdAmount,
    expectedCurrency: String(env.EXPECTED_CURRENCY || "SEK").toUpperCase(),
  };
}

/**
 * Remove public principals (allUsers, allAuthenticatedUsers) from an IAM policy
 * while preserving version, etag, kind, resourceId, and all non-public bindings.
 */
export function stripPublicMembers(policy) {
  const sourceBindings = Array.isArray(policy?.bindings) ? policy.bindings : [];
  let removedCount = 0;
  const bindings = [];

  for (const binding of sourceBindings) {
    const members = Array.isArray(binding.members) ? binding.members : [];
    const kept = members.filter((member) => {
      if (PUBLIC_MEMBERS.has(member)) {
        removedCount += 1;
        return false;
      }
      return true;
    });
    if (kept.length > 0) {
      bindings.push({ ...binding, members: kept });
    }
  }

  return {
    changed: removedCount > 0,
    removedCount,
    policy: {
      ...policy,
      bindings,
    },
  };
}

/**
 * Decide whether a Cloud Billing Budget notification payload should trigger a lock.
 * Triggers strictly on actual spend (costAmount >= thresholdAmount), never on
 * forecastThresholdExceeded alone or below-threshold periodic notifications.
 */
export function evaluateBudgetEvent(payload, { thresholdAmount, expectedCurrency }) {
  const rawCost = payload?.costAmount;
  if (
    rawCost === undefined ||
    rawCost === null ||
    rawCost === "" ||
    typeof rawCost === "boolean"
  ) {
    return { action: "ignored", reason: "invalid_cost_amount" };
  }

  const costAmount = Number(rawCost);
  if (!Number.isFinite(costAmount)) {
    return { action: "ignored", reason: "invalid_cost_amount" };
  }

  const currencyCode = String(payload?.currencyCode || "").toUpperCase();
  if (currencyCode !== String(expectedCurrency || "").toUpperCase()) {
    return { action: "ignored", reason: "currency_mismatch", currencyCode };
  }

  if (costAmount < thresholdAmount) {
    return { action: "noop", costAmount, thresholdAmount, currencyCode };
  }

  return { action: "lock", costAmount, thresholdAmount, currencyCode };
}

async function getAccessToken() {
  const res = await fetch(
    "http://metadata.google.internal/computeMetadata/v1/instance/service-accounts/default/token",
    { headers: { "Metadata-Flavor": "Google" } },
  );
  if (!res.ok) {
    const text = await res.text();
    throw new Error(`Metadata token fetch failed (${res.status}): ${text}`);
  }
  const data = await res.json();
  if (!data?.access_token) {
    throw new Error("Metadata token response missing access_token");
  }
  return data.access_token;
}

async function withEtagRetry(label, fn) {
  for (let attempt = 1; attempt <= MAX_ETAG_RETRIES; attempt += 1) {
    const result = await fn();
    if (!result.conflict) {
      return result.value;
    }
    console.warn(
      JSON.stringify({
        event: "iam_etag_conflict_retry",
        target: label,
        attempt,
        status: result.status,
      }),
    );
  }
  throw new Error(`Exhausted ${MAX_ETAG_RETRIES} IAM etag retries for ${label}`);
}

async function lockGcsBucket(bucket, token) {
  const target = `gs://${bucket}`;
  const baseUrl = `https://storage.googleapis.com/storage/v1/b/${encodeURIComponent(bucket)}/iam`;
  const authHeaders = { Authorization: `Bearer ${token}` };

  return withEtagRetry(target, async () => {
    const getRes = await fetch(`${baseUrl}?optionsRequestedPolicyVersion=3`, {
      headers: authHeaders,
    });
    if (!getRes.ok) {
      const text = await getRes.text();
      throw new Error(`GCS getIam failed for ${target} (${getRes.status}): ${text}`);
    }
    const policy = await getRes.json();
    const { changed, removedCount, policy: updatedPolicy } = stripPublicMembers(policy);
    if (!changed) {
      return { conflict: false, value: { target, status: "already_locked", removedCount: 0 } };
    }

    const putRes = await fetch(baseUrl, {
      method: "PUT",
      headers: { ...authHeaders, "Content-Type": "application/json" },
      body: JSON.stringify(updatedPolicy),
    });
    if (putRes.status === 409 || putRes.status === 412) {
      return { conflict: true, status: putRes.status };
    }
    if (!putRes.ok) {
      const text = await putRes.text();
      throw new Error(`GCS setIam failed for ${target} (${putRes.status}): ${text}`);
    }
    return { conflict: false, value: { target, status: "locked", removedCount } };
  });
}

async function lockCloudRunService({ projectId, region, service }, token) {
  const base =
    `https://run.googleapis.com/v2/projects/${encodeURIComponent(projectId)}` +
    `/locations/${encodeURIComponent(region)}` +
    `/services/${encodeURIComponent(service)}`;
  const authHeaders = { Authorization: `Bearer ${token}` };

  return withEtagRetry(service, async () => {
    const getRes = await fetch(`${base}:getIamPolicy?options.requestedPolicyVersion=3`, {
      headers: authHeaders,
    });
    if (!getRes.ok) {
      const text = await getRes.text();
      throw new Error(`Cloud Run getIamPolicy failed for ${service} (${getRes.status}): ${text}`);
    }
    const policy = await getRes.json();
    const { changed, removedCount, policy: updatedPolicy } = stripPublicMembers(policy);
    if (!changed) {
      return { conflict: false, value: { target: service, status: "already_locked", removedCount: 0 } };
    }

    const setRes = await fetch(`${base}:setIamPolicy`, {
      method: "POST",
      headers: { ...authHeaders, "Content-Type": "application/json" },
      body: JSON.stringify({
        policy: {
          version: policy.version || 1,
          etag: policy.etag,
          bindings: updatedPolicy.bindings,
        },
      }),
    });
    if (setRes.status === 409 || setRes.status === 412) {
      return { conflict: true, status: setRes.status };
    }
    if (!setRes.ok) {
      const text = await setRes.text();
      throw new Error(`Cloud Run setIamPolicy failed for ${service} (${setRes.status}): ${text}`);
    }
    return { conflict: false, value: { target: service, status: "locked", removedCount } };
  });
}

function sendJson(res, statusCode, body) {
  const payload = JSON.stringify(body);
  res.writeHead(statusCode, {
    "Content-Type": "application/json",
    "Content-Length": Buffer.byteLength(payload),
  });
  res.end(payload);
}

function readBody(req, maxBytes) {
  return new Promise((resolve, reject) => {
    const chunks = [];
    let total = 0;
    req.on("data", (chunk) => {
      total += chunk.length;
      if (total > maxBytes) {
        reject(new Error(`Request body exceeded ${maxBytes} bytes`));
        req.destroy();
        return;
      }
      chunks.push(chunk);
    });
    req.on("end", () => resolve(Buffer.concat(chunks).toString("utf8")));
    req.on("error", reject);
  });
}

export function createServer(config = loadConfig()) {
  return http.createServer(async (req, res) => {
    const url = new URL(req.url || "/", `http://${req.headers.host || "localhost"}`);

    if (req.method === "GET" && url.pathname === "/healthz") {
      sendJson(res, 200, {
        ok: true,
        projectId: config.projectId,
        region: config.region,
        videoBucket: config.videoBucket,
        services: config.services,
        thresholdAmount: config.thresholdAmount,
        expectedCurrency: config.expectedCurrency,
      });
      return;
    }

    if (req.method !== "POST" || url.pathname !== "/") {
      sendJson(res, 404, { error: "not_found" });
      return;
    }

    let payload;
    let messageId = null;
    try {
      const rawBody = await readBody(req, MAX_BODY_BYTES);
      const envelope = JSON.parse(rawBody);
      messageId = envelope?.message?.messageId || null;
      const encodedData = envelope?.message?.data;
      if (typeof encodedData !== "string" || encodedData.length === 0) {
        throw new Error("Missing message.data in Pub/Sub push envelope");
      }
      const decoded = Buffer.from(encodedData, "base64").toString("utf8");
      payload = JSON.parse(decoded);
    } catch (err) {
      // Ack malformed payloads with 204 so Pub/Sub does not retry poison messages forever.
      console.error(
        JSON.stringify({
          event: "invalid_pubsub_payload",
          messageId,
          error: err instanceof Error ? err.message : String(err),
        }),
      );
      res.writeHead(204);
      res.end();
      return;
    }

    const evaluation = evaluateBudgetEvent(payload, config);
    if (evaluation.action !== "lock") {
      console.log(
        JSON.stringify({
          event: "budget_event_skipped",
          messageId,
          budgetDisplayName: payload?.budgetDisplayName || null,
          forecastThresholdExceeded: payload?.forecastThresholdExceeded ?? null,
          alertThresholdExceeded: payload?.alertThresholdExceeded ?? null,
          ...evaluation,
        }),
      );
      sendJson(res, 200, evaluation);
      return;
    }

    let token;
    try {
      token = await getAccessToken();
    } catch (err) {
      console.error(
        JSON.stringify({
          event: "killswitch_token_error",
          messageId,
          error: err instanceof Error ? err.message : String(err),
        }),
      );
      sendJson(res, 500, { error: "token_fetch_failed" });
      return;
    }

    const tasks = [
      lockGcsBucket(config.videoBucket, token),
      ...config.services.map((service) =>
        lockCloudRunService(
          { projectId: config.projectId, region: config.region, service },
          token,
        ),
      ),
    ];

    const settled = await Promise.allSettled(tasks);
    const results = settled.map((entry) =>
      entry.status === "fulfilled"
        ? { ok: true, ...entry.value }
        : { ok: false, error: entry.reason instanceof Error ? entry.reason.message : String(entry.reason) },
    );
    const hasFailure = results.some((r) => !r.ok);

    if (hasFailure) {
      console.error(
        JSON.stringify({
          event: "killswitch_partial_failure",
          messageId,
          budgetDisplayName: payload?.budgetDisplayName || null,
          costAmount: evaluation.costAmount,
          thresholdAmount: evaluation.thresholdAmount,
          currencyCode: evaluation.currencyCode,
          results,
        }),
      );
      sendJson(res, 500, { error: "lock_failed", results });
      return;
    }

    console.log(
      JSON.stringify({
        event: "killswitch_executed",
        messageId,
        budgetDisplayName: payload?.budgetDisplayName || null,
        costAmount: evaluation.costAmount,
        thresholdAmount: evaluation.thresholdAmount,
        currencyCode: evaluation.currencyCode,
        results,
      }),
    );
    sendJson(res, 200, { status: "locked", ...evaluation, results });
  });
}

if (process.argv[1] === fileURLToPath(import.meta.url)) {
  const config = loadConfig();
  const server = createServer(config);
  server.listen(config.port, () => {
    console.log(
      JSON.stringify({
        event: "killswitch_listening",
        port: config.port,
        projectId: config.projectId,
        region: config.region,
        videoBucket: config.videoBucket,
        services: config.services,
        thresholdAmount: config.thresholdAmount,
        expectedCurrency: config.expectedCurrency,
      }),
    );
  });
}
