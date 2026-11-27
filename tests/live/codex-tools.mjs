// Opt-in Pi 1.5.2 subscription smoke test. No session or credential writes.
import assert from "node:assert/strict";
import { mkdtemp, rm } from "node:fs/promises";
import { tmpdir, homedir } from "node:os";
import { join } from "node:path";

const work = await mkdtemp(join(tmpdir(), "pi-compaction-tools-"));
const originalCwd = process.cwd();
const savedEnv = Object.fromEntries(["CODEX_HOME", "PI_CODING_AGENT_DIR", "PI_OPENAI_SERVER_COMPACTION_ENABLED"].map((key) => [key, process.env[key]]));
process.env.CODEX_HOME = join(work, "codex");
process.env.PI_CODING_AGENT_DIR = join(work, "agent");
process.env.PI_OPENAI_SERVER_COMPACTION_ENABLED = "1";
process.chdir(work);
let session;
const deadline = setTimeout(() => { console.error("Live test deadline exceeded"); process.exit(1); }, 180_000);
try {
  const sdkUrl = import.meta.resolve("@earendil-works/pi-coding-agent");
  const { createAgentSession, DefaultResourceLoader, ModelRuntime, SessionManager, SettingsManager } = await import(sdkUrl);
  const { ReadOnlyAuthStorage } = await import(new URL("./core/auth-storage.js", sdkUrl));
  const { default: extension } = await import("../../src/index.ts");
  const modelRuntime = await ModelRuntime.create({
    credentials: new ReadOnlyAuthStorage(process.env.PI_COMPACTION_TEST_AUTH ?? join(homedir(), ".pi", "agent", "auth.json")),
    modelsPath: null,
    refreshOnCreate: false,
  });
  const modelId = process.env.PI_COMPACTION_TEST_MODEL ?? "gpt-6-sol";
  const model = modelRuntime.getModel("openai-codex", modelId);
  assert.ok(model, `Missing openai-codex/${modelId}`);
  assert.equal(model.compat?.supportsAdditionalTools, true);
  assert.equal(model.compat?.supportsMidConvoSystemMessages, true);
  const settingsManager = SettingsManager.inMemory({ compaction: { enabled: false, keepRecentTokens: 1000 }, retry: { enabled: false } });
  let calls = 0;
  let compacted = false;
  const requests = [];
  const observer = (pi) => {
    pi.registerTool({
      name: "compaction_probe", label: "Compaction probe", description: "Return a harmless constant for a tool availability test.",
      parameters: { type: "object", properties: {}, additionalProperties: false },
      execute: async () => { calls++; return { content: [{ type: "text", text: "PROBE_OK" }], details: {} }; },
    });
    pi.on("before_provider_request", (event) => {
      if (!compacted) return;
      const input = event.payload.input ?? [];
      requests.push({
        artifacts: input.filter((item) => item.type === "compaction").length,
        tools: input.filter((item) => item.type === "additional_tools").flatMap((item) => item.tools).map((tool) => tool.name),
        topLevelTools: event.payload.tools !== undefined,
      });
    });
  };
  const resourceLoader = new DefaultResourceLoader({
    cwd: work, agentDir: join(work, "agent"), settingsManager,
    noExtensions: true, noSkills: true, noPromptTemplates: true, noThemes: true, noContextFiles: true,
    extensionFactories: [extension, observer],
    systemPrompt: "You are a tool availability test assistant. Call compaction_probe exactly once whenever asked, then say done.",
  });
  await resourceLoader.reload();
  const created = await createAgentSession({
    cwd: work, agentDir: join(work, "agent"), modelRuntime, model, thinkingLevel: "minimal",
    resourceLoader, settingsManager, sessionManager: SessionManager.inMemory(work), tools: ["compaction_probe"],
  });
  assert.deepEqual(created.extensionsResult.errors, []);
  session = created.session;
  await session.bindExtensions({});
  assert.deepEqual(session.getActiveToolNames(), ["compaction_probe"]);
  await session.prompt("Call compaction_probe once.");
  assert.equal(calls, 1, "baseline tool execution");
  console.log(`baseline tool passed: openai-codex/${modelId}`);
  await session.prompt(`Reply with READY without calling any tool. Ignore this harmless padding: ${"context-padding ".repeat(7000)}`);
  assert.equal(calls, 1);
  const result = await session.compact("Summarize the harmless tool test briefly.");
  const remote = result.details?.remoteCompaction;
  assert.equal(remote?.implementation, "responses_compaction_v2", "must use real remote compaction, not local fallback");
  assert.ok(remote.replacementHistory.some((item) => item.type === "compaction"));
  compacted = true;
  for (let index = 0; index < 2; index++) {
    await session.prompt("Call compaction_probe exactly once now, then say done.");
    assert.equal(calls, index + 2, "post-compaction tool execution");
  }
  assert.ok(requests.length >= 2);
  for (const request of requests) {
    assert.ok(request.artifacts > 0, "opaque history survives");
    assert.deepEqual(request.tools, ["compaction_probe"]);
    assert.equal(request.topLevelTools, false);
  }
  console.log(JSON.stringify({ model: modelId, baselineCalls: 1, postCompactionCalls: calls - 1, requests, remoteCompaction: true }));
} finally {
  clearTimeout(deadline);
  session?.dispose();
  process.chdir(originalCwd);
  for (const [key, value] of Object.entries(savedEnv)) {
    if (value === undefined) delete process.env[key]; else process.env[key] = value;
  }
  await rm(work, { recursive: true, force: true });
}
