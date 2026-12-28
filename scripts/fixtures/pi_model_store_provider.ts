import { appendFileSync } from "node:fs";

function record(event, fields) {
  appendFileSync("/tmp/model-store-pi.jsonl", JSON.stringify({ event, pid: process.pid, ...fields }) + "\n");
}

export default function (pi) {
  pi.registerProvider("store-fixture", {
    baseUrl: "http://127.0.0.1:1",
    api: "openai-completions",
    apiKey: "synthetic-fixture-key",
    models: [],
    async refreshModels(context) {
      const models = context.stored?.models ?? [];
      record("restore", { allowNetwork: context.allowNetwork, models: models.map((m) => m.id) });
      if (context.allowNetwork) throw new Error("fixture requires offline Pi");
      // Pi's extension provider adapter publishes this returned list in memory.
      // No persist option: a read-only registry probe must not write the store.
      return models;
    },
    streamSimple() {
      record("unexpected-stream", {});
      throw new Error("acceptance scenario never requests a model response");
    },
  });
  for (const event of ["session_start", "model_select", "thinking_level_select"]) {
    pi.on(event, (detail, ctx) => {
      record(event, {
        reason: detail.reason,
        provider: ctx.model?.provider,
        model: ctx.model?.id,
        contextWindow: ctx.model?.contextWindow,
        effort: ctx.thinkingLevel,
      });
    });
  }
}
