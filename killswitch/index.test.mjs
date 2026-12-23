import test from "node:test";
import assert from "node:assert/strict";
import { evaluateBudgetEvent, stripPublicMembers } from "./index.mjs";

const CONFIG = { thresholdAmount: 500, expectedCurrency: "SEK" };

test("evaluateBudgetEvent: below threshold is noop", () => {
  const res = evaluateBudgetEvent({ costAmount: 12.5, currencyCode: "SEK" }, CONFIG);
  assert.deepEqual(res, {
    action: "noop",
    costAmount: 12.5,
    thresholdAmount: 500,
    currencyCode: "SEK",
  });
});

test("evaluateBudgetEvent: exact threshold triggers lock", () => {
  const res = evaluateBudgetEvent({ costAmount: 500, currencyCode: "SEK" }, CONFIG);
  assert.deepEqual(res, {
    action: "lock",
    costAmount: 500,
    thresholdAmount: 500,
    currencyCode: "SEK",
  });
});

test("evaluateBudgetEvent: above threshold triggers lock", () => {
  const res = evaluateBudgetEvent({ costAmount: 512.34, currencyCode: "SEK" }, CONFIG);
  assert.deepEqual(res, {
    action: "lock",
    costAmount: 512.34,
    thresholdAmount: 500,
    currencyCode: "SEK",
  });
});

test("evaluateBudgetEvent: forecast-only alert below threshold is noop", () => {
  const res = evaluateBudgetEvent(
    { costAmount: 42, forecastThresholdExceeded: 1.0, currencyCode: "SEK" },
    CONFIG,
  );
  assert.deepEqual(res, {
    action: "noop",
    costAmount: 42,
    thresholdAmount: 500,
    currencyCode: "SEK",
  });
});

test("evaluateBudgetEvent: wrong currency is ignored", () => {
  const res = evaluateBudgetEvent({ costAmount: 600, currencyCode: "USD" }, CONFIG);
  assert.deepEqual(res, {
    action: "ignored",
    reason: "currency_mismatch",
    currencyCode: "USD",
  });
});

test("evaluateBudgetEvent: missing or invalid costAmount is ignored", () => {
  assert.deepEqual(evaluateBudgetEvent({ currencyCode: "SEK" }, CONFIG), {
    action: "ignored",
    reason: "invalid_cost_amount",
  });
  assert.deepEqual(evaluateBudgetEvent({ costAmount: null, currencyCode: "SEK" }, CONFIG), {
    action: "ignored",
    reason: "invalid_cost_amount",
  });
  assert.deepEqual(evaluateBudgetEvent({ costAmount: "not-a-number", currencyCode: "SEK" }, CONFIG), {
    action: "ignored",
    reason: "invalid_cost_amount",
  });
  assert.deepEqual(evaluateBudgetEvent({ costAmount: NaN, currencyCode: "SEK" }, CONFIG), {
    action: "ignored",
    reason: "invalid_cost_amount",
  });
});

test("stripPublicMembers: GCS bucket policy preserves legacy bindings and etag", () => {
  const policy = {
    kind: "storage#policy",
    resourceId: "projects/_/buckets/opendodgeball-stats-videos",
    version: 1,
    etag: "CAM=",
    bindings: [
      {
        role: "roles/storage.legacyBucketOwner",
        members: ["projectEditor:opendodgeball-stats", "projectOwner:opendodgeball-stats"],
      },
      {
        role: "roles/storage.legacyBucketReader",
        members: ["projectViewer:opendodgeball-stats"],
      },
      {
        role: "roles/storage.legacyObjectOwner",
        members: ["projectEditor:opendodgeball-stats", "projectOwner:opendodgeball-stats"],
      },
      {
        role: "roles/storage.legacyObjectReader",
        members: ["projectViewer:opendodgeball-stats"],
      },
      {
        role: "roles/storage.objectViewer",
        members: ["allUsers"],
      },
    ],
  };

  const first = stripPublicMembers(policy);
  assert.equal(first.changed, true);
  assert.equal(first.removedCount, 1);
  assert.equal(first.policy.kind, "storage#policy");
  assert.equal(first.policy.resourceId, policy.resourceId);
  assert.equal(first.policy.version, 1);
  assert.equal(first.policy.etag, "CAM=");
  assert.equal(first.policy.bindings.length, 4);
  assert.equal(
    first.policy.bindings.some((b) => b.role === "roles/storage.objectViewer"),
    false,
  );

  // Idempotent on second call
  const second = stripPublicMembers(first.policy);
  assert.equal(second.changed, false);
  assert.equal(second.removedCount, 0);
  assert.deepEqual(second.policy, first.policy);
});

test("stripPublicMembers: Cloud Run policy keeps budget-killswitch-sa and removes allUsers", () => {
  const policy = {
    version: 1,
    etag: "BwZjMmOexFE=",
    bindings: [
      { role: "roles/run.invoker", members: ["allUsers"] },
      {
        role: "roles/run.admin",
        members: ["serviceAccount:budget-killswitch-sa@opendodgeball-stats.iam.gserviceaccount.com"],
      },
    ],
  };

  const res = stripPublicMembers(policy);
  assert.equal(res.changed, true);
  assert.equal(res.removedCount, 1);
  assert.equal(res.policy.etag, "BwZjMmOexFE=");
  assert.deepEqual(res.policy.bindings, [
    {
      role: "roles/run.admin",
      members: ["serviceAccount:budget-killswitch-sa@opendodgeball-stats.iam.gserviceaccount.com"],
    },
  ]);
});

test("stripPublicMembers: Cloud Run policy with only allUsers produces empty bindings", () => {
  const policy = {
    version: 1,
    etag: "BwZi6KKiTZ4=",
    bindings: [{ role: "roles/run.invoker", members: ["allUsers"] }],
  };

  const res = stripPublicMembers(policy);
  assert.equal(res.changed, true);
  assert.equal(res.removedCount, 1);
  assert.equal(res.policy.etag, "BwZi6KKiTZ4=");
  assert.deepEqual(res.policy.bindings, []);
});

test("stripPublicMembers: removes allAuthenticatedUsers alongside allUsers", () => {
  const policy = {
    version: 1,
    etag: "ETAG1",
    bindings: [
      {
        role: "roles/run.invoker",
        members: ["allUsers", "allAuthenticatedUsers", "user:chriskillander@gmail.com"],
      },
    ],
  };

  const res = stripPublicMembers(policy);
  assert.equal(res.changed, true);
  assert.equal(res.removedCount, 2);
  assert.deepEqual(res.policy.bindings, [
    {
      role: "roles/run.invoker",
      members: ["user:chriskillander@gmail.com"],
    },
  ]);
});
