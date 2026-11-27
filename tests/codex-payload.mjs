import assert from "node:assert/strict";
import { createRequire } from "node:module";
import { realpathSync } from "node:fs";
import { dirname, join } from "node:path";
import { test } from "node:test";
import { fileURLToPath, pathToFileURL } from "node:url";

import extension from "../src/index.ts";
import { toLegacyContext } from "../src/pi-context.ts";
import { selectInputItemsForContinuation } from "../src/openai-ws-stream.ts";
import { applyRemoteHistoryPayloadPatch, modelKey } from "../src/openai.ts";
import { clearContinuationState, getContinuationState, clearRemoteCompactionState, getRemoteCompactionState, setRemoteCompactionState } from "../src/state.ts";

// The installed Pi package may expose only an ESM import condition, so
// createRequire.resolve cannot always find its entrypoint. Import its resolved
// files by absolute URL in that case; do not copy the converter into this test.
const require = createRequire(import.meta.url);
let piAiDir;
try {
  piAiDir = dirname(dirname(fileURLToPath(pathToFileURL(require.resolve("@earendil-works/pi-ai")))));
} catch (error) {
  if (error.code !== "ERR_PACKAGE_PATH_NOT_EXPORTED") throw error;
  piAiDir = realpathSync(join(dirname(fileURLToPath(import.meta.url)), "..", "node_modules", "@earendil-works", "pi-ai"));
}
const piAi = await import(pathToFileURL(join(piAiDir, "dist", "index.js")).href);
let responses = {};
try {
  responses = await import(pathToFileURL(join(piAiDir, "dist", "api", "openai-responses-shared.js")).href);
} catch (error) {
  if (error.code !== "ERR_MODULE_NOT_FOUND") throw error;
}
const hasTranscriptConverters = [
  piAi.normalizeContext,
  piAi.getInitialSystemMessage,
  piAi.getSystemMessageText,
  piAi.getCurrentSystemMessage,
  responses.convertResponsesMessages,
  responses.convertResponsesTools,
].every((helper) => typeof helper === "function");
const pi152 = { skip: !hasTranscriptConverters && "Installed Pi predates transcript converters" };

const model = {
  api: "openai-codex-responses",
  provider: "openai-codex",
  id: "gpt-5.4",
  reasoning: true,
  input: ["text"],
  compat: { supportsAdditionalTools: true, supportsMidConvoSystemMessages: true },
};
const tool = (name, description) => ({
  name,
  description,
  parameters: { type: "object", properties: { query: { type: "string" } } },
});
const initialTools = [tool("read", "Read files"), tool("write", "Write files")];
const artifact = { type: "compaction", encrypted_content: "opaque-remote-state" };
const call = { type: "function_call", name: "read", call_id: "call_1", arguments: "{}" };
const result = { type: "function_call_output", call_id: "call_1", output: "file contents" };
const continuation = { role: "user", content: [{ type: "input_text", text: "continue" }] };
const oldTools = [{ type: "function", name: "original_top_level" }];
let nextId = 0;

function mockExtension() {
  const hooks = new Map();
  const pi = {
    registerProvider() {},
    on(name, handler) { hooks.set(name, handler); },
  };
  extension(pi);
  return hooks;
}

function fixture(hooks, remote = true) {
  const sessionId = `codex-payload-${++nextId}`;
  if (remote) {
    setRemoteCompactionState(sessionId, {
      compactionEntryId: "compaction-entry",
      modelKey: modelKey(model),
      replacementHistory: [artifact],
      explicitHistory: [artifact, call, result, continuation],
    });
  }
  const ctx = {
    cwd: dirname(fileURLToPath(import.meta.url)),
    model,
    hasUI: false,
    sessionManager: { getSessionId: () => sessionId },
  };
  return { ctx, close: () => clearRemoteCompactionState(sessionId) };
}

function currentRequest(hooks, ctx, { messages, tools = initialTools, controls = [] }) {
  const context = piAi.normalizeContext({ systemPrompt: "Base prompt", tools, messages });
  const before = structuredClone(context.messages);
  const folded = hooks.get("context_with_system")?.({ messages: context.messages }, ctx);
  const transcript = folded?.messages ?? context.messages;
  const head = piAi.getInitialSystemMessage(transcript);
  const input = responses.convertResponsesMessages(model, { messages: transcript }, new Set([model.provider]), {
    includeSystemPrompt: false,
    supportsMidConvoSystemMessages: true,
    supportsAdditionalTools: true,
    toolOptions: { strict: null, supportsStrictMode: true },
  });
  const payload = {
    model: model.id,
    input: [...input, ...controls],
    instructions: head ? piAi.getSystemMessageText(head) : "",
    reasoning: { effort: "high" },
    text: { verbosity: "medium" },
    store: false,
    metadata: { source: "current-request" },
    messages: [{ role: "user", content: "legacy" }],
    previous_response_id: "stale-response-id",
  };
  const saved = structuredClone(payload);
  const patched = hooks.get("before_provider_request")({ payload, model }, ctx);
  assert.deepEqual(context.messages, before, "folding must not mutate Pi's transcript");
  assert.deepEqual(payload, saved, "patching must not mutate the provider's payload");
  return { patched, payload, transcript };
}

function historyAndControls(patched, expectedControls) {
  assert.deepEqual(patched.input, [artifact, ...expectedControls, call, result, continuation]);
  assert.equal("messages" in patched, false);
  assert.equal("previous_response_id" in patched, false);
}

test("Codex first continuation folds the current prompt and tools without losing remote history", pi152, () => {
  const hooks = mockExtension();
  assert.ok(hooks.has("context_with_system"));
  const { ctx, close } = fixture(hooks);
  try {
    const { patched, payload, transcript } = currentRequest(hooks, ctx, {
      messages: [{ role: "user", content: "continue", timestamp: 1 }],
    });
    assert.equal(transcript.filter((message) => message.role === "system").length, 1);
    assert.equal(patched.instructions, "Base prompt");
    assert.deepEqual(transcript[0].toolsAdded, initialTools);
    assert.equal("tools" in patched, false, "Pi 1.5.2 has no top-level tools in this mode");
    historyAndControls(patched, [{ type: "additional_tools", role: "developer",
      tools: responses.convertResponsesTools(initialTools, { strict: null, supportsStrictMode: true }) }]);
    for (const field of ["model", "instructions", "tools", "reasoning", "text", "store", "metadata"]) {
      assert.deepEqual(patched[field], payload[field], `preserve ${field}`);
    }
  } finally { close(); }
});

test("Codex later requests use the current complete tool set for additions, replacement, removal, and re-add", pi152, () => {
  const hooks = mockExtension();
  const { ctx, close } = fixture(hooks);
  const read = initialTools[0];
  const write = initialTools[1];
  const replacement = { ...tool("read", "Read files with new schema"),
    parameters: { type: "object", properties: { path: { type: "string" } }, required: ["path"] } };
  const search = tool("search", "Search files");
  const cases = [
    { label: "add", deltas: [{ toolsAdded: [search] }], expected: [read, write, search] },
    { label: "same-name replacement", deltas: [{ toolsRemoved: [read], toolsAdded: [replacement] }], expected: [write, replacement] },
    { label: "remove subset", deltas: [{ toolsRemoved: [write] }], expected: [read] },
    { label: "remove all", deltas: [{ toolsRemoved: [read, write] }], expected: [] },
    { label: "re-add", deltas: [{ toolsRemoved: [read, write] }, { toolsAdded: [replacement] }], expected: [replacement] },
  ];
  try {
    for (const { label, deltas, expected } of cases) {
      const { patched, transcript } = currentRequest(hooks, ctx, {
        messages: [
          ...deltas.map((delta, index) => ({ role: "system", content: "", timestamp: index + 1, ...delta })),
          { role: "user", content: "continue", timestamp: 10 },
        ],
        tools: initialTools,
      });
      assert.deepEqual(transcript[0].toolsAdded ?? [], expected, label);
      const declarations = patched.input.filter((item) => item.type === "additional_tools");
      assert.deepEqual(declarations.flatMap((item) => item.tools),
        responses.convertResponsesTools(expected, { strict: null, supportsStrictMode: true }), label);
      assert.equal(declarations.length, expected.length ? 1 : 0, label);
      assert.equal("tools" in patched, false);
      historyAndControls(patched, declarations);
    }
  } finally { close(); }
});

test("Codex prompt section replacement and deletion plus content appends become current instructions", pi152, () => {
  const hooks = mockExtension();
  const { ctx, close } = fixture(hooks);
  try {
    const { patched, transcript } = currentRequest(hooks, ctx, {
      messages: [
        { role: "system", content: "First addition", sections: { policy: "Old policy", obsolete: "Remove me" }, timestamp: 1 },
        { role: "system", content: "Second addition", sections: { policy: "New policy", obsolete: null }, timestamp: 2 },
        { role: "user", content: "continue", timestamp: 3 },
      ],
    });
    assert.deepEqual(transcript[0].sections, { policy: "New policy" });
    assert.equal(patched.instructions, "Base prompt\n\nFirst addition\n\nSecond addition\n\nNew policy");
    assert.doesNotMatch(patched.instructions, /Old policy|Remove me/);
    historyAndControls(patched, patched.input.filter((item) => item.type === "additional_tools"));
  } finally { close(); }
});

test("Codex keeps current input controls in order after the last artifact, never stale remote controls", pi152, () => {
  const hooks = mockExtension();
  const { ctx, close } = fixture(hooks);
  try {
    const sessionId = ctx.sessionManager.getSessionId();
    const state = getRemoteCompactionState(sessionId);
    const stale = { type: "additional_tools", role: "developer", tools: [{ name: "stale" }] };
    const stalePrompt = { role: "developer", content: "stale instructions" };
    const olderArtifact = { type: "compaction", encrypted_content: "older artifact" };
    state.explicitHistory = [olderArtifact, stale, artifact, stalePrompt, call, result, continuation];
    const originalHistory = structuredClone(state.explicitHistory);
    const controls = [
      { type: "additional_tools", role: "developer", tools: [{ name: "current" }] },
      { type: "configuration_update", reasoning: { effort: "low" } },
      { role: "system", content: "Current system control" },
      { role: "developer", content: "Current developer control" },
    ];
    const { patched, payload } = currentRequest(hooks, ctx, {
      messages: [{ role: "user", content: "continue", timestamp: 1 }],
      controls,
    });
    const currentDeclarations = payload.input.filter((item) => item.type === "additional_tools")[0];
    assert.deepEqual(patched.input, [olderArtifact, artifact, currentDeclarations, ...controls, call, result, continuation]);
    assert.deepEqual(state.explicitHistory, originalHistory, "remote history is not mutated");
    assert.deepEqual(patched.tools, payload.tools);
    assert.equal(JSON.stringify(patched).includes("stale"), false);
  } finally { close(); }
});

test("WS context bridge resolves transcript tools and prompt without mutating the provider context", pi152, () => {
  const context = piAi.normalizeContext({ systemPrompt: "Base", tools: initialTools, messages: [
    { role: "system", content: "Extra", sections: { policy: "old", obsolete: "gone" }, toolsRemoved: [{ name: "write" }], timestamp: 1 },
    { role: "system", content: "", sections: { policy: "new", obsolete: null }, toolsAdded: [tool("read", "replacement")], timestamp: 2 },
    { role: "user", content: "continue", timestamp: 3 },
  ] });
  const saved = structuredClone(context);
  const legacy = toLegacyContext(context);
  assert.equal(legacy.systemPrompt, "Base\n\nExtra\n\nnew");
  assert.deepEqual(legacy.tools, [tool("read", "replacement")]);
  assert.deepEqual(legacy.messages, [context.messages.at(-1)]);
  assert.deepEqual(context, saved);
});

test("direct continuation offsets exclude system updates and include the completed assistant", pi152, () => {
  const hooks = mockExtension();
  const { ctx, close } = fixture(hooks, false);
  ctx.model = { ...model, provider: "openai", api: "openai-responses" };
  const user = { role: "user", content: "old", timestamp: 1 };
  const assistant = { role: "assistant", provider: "openai", model: model.id, responseId: "resp_done", stopReason: "stop", content: [{ type: "text", text: "done" }] };
  const system = { role: "system", content: "update", timestamp: 2 };
  const branch = [system, user, system].map((message, index) => ({ type: "message", id: String(index), message }));
  ctx.sessionManager.getBranch = () => branch;
  try {
    hooks.get("message_end")({ message: assistant }, ctx);
    assert.equal(getContinuationState(ctx.sessionManager.getSessionId()).contextLength, 2);
    branch.push({ type: "message", id: "assistant", message: assistant });
    hooks.get("message_end")({ message: assistant }, ctx);
    assert.equal(getContinuationState(ctx.sessionManager.getSessionId()).contextLength, 2, "already persisted assistant is not counted twice");
    const context = toLegacyContext(piAi.normalizeContext({ messages: [system, user, system, assistant, system, { role: "user", content: "next", timestamp: 3 }] }));
    const input = selectInputItemsForContinuation({
      context, model, session: { lastContextLength: 2 }, currentModelKey: modelKey(ctx.model), previousResponseId: "resp_done",
    });
    assert.deepEqual(input, [{ type: "message", role: "user", content: "next" }]);
  } finally { clearContinuationState(ctx.sessionManager.getSessionId()); close(); }
});

test("legacy top-level tools and instructions are unchanged", () => {
  const payload = { tools: oldTools, instructions: "legacy prompt", input: [{ role: "user", content: "portable summary" }], previous_response_id: "old" };
  const history = [artifact, continuation];
  assert.deepEqual(applyRemoteHistoryPayloadPatch({ payload, explicitHistory: history }), {
    tools: oldTools, instructions: "legacy prompt", input: history,
  });
  assert.equal(payload.previous_response_id, "old");
});

test("Codex hook gates on remote state, model, and disabled config", pi152, () => {
  const hooks = mockExtension();
  const { ctx, close } = fixture(hooks, false);
  const messages = piAi.normalizeContext({ systemPrompt: "base", tools: initialTools, messages: [{ role: "system", content: "later", timestamp: 1 }] }).messages;
  try {
    assert.equal(hooks.get("context_with_system")({ messages }, ctx), undefined);
    assert.equal(hooks.get("before_provider_request")({ payload: { model: model.id, input: [] } }, ctx), undefined);
    const wrong = { ...ctx, model: { ...model, id: "other-model" } };
    setRemoteCompactionState(ctx.sessionManager.getSessionId(), {
      compactionEntryId: "compaction-entry", modelKey: modelKey(model), replacementHistory: [artifact], explicitHistory: [artifact],
    });
    assert.equal(hooks.get("context_with_system")({ messages }, wrong), undefined);
    assert.equal(hooks.get("before_provider_request")({ payload: { model: wrong.model.id, input: [] } }, wrong), undefined);
    const prior = process.env.PI_OPENAI_SERVER_COMPACTION_ENABLED;
    process.env.PI_OPENAI_SERVER_COMPACTION_ENABLED = "false";
    try {
      assert.equal(hooks.get("context_with_system")({ messages }, ctx), undefined);
      assert.equal(hooks.get("before_provider_request")({ payload: { model: model.id, input: [] } }, ctx), undefined);
    } finally {
      if (prior === undefined) delete process.env.PI_OPENAI_SERVER_COMPACTION_ENABLED;
      else process.env.PI_OPENAI_SERVER_COMPACTION_ENABLED = prior;
    }
  } finally { close(); }
});
