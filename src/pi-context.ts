import * as piAi from "@earendil-works/pi-ai";
import type { Context, StreamFunction } from "@earendil-works/pi-ai";

type ProviderContext = Parameters<StreamFunction>[1];

// Pi 1.5.2 passes a transcript with prompt/tool changes in system messages.
// Pi 0.80.9 passes the legacy Context directly and has no replay helpers.
const helpers = piAi as typeof piAi & {
  getCurrentSystemPrompt?: (messages: Context["messages"]) => string;
  getCurrentTools?: (messages: Context["messages"]) => NonNullable<Context["tools"]>;
};

export function toLegacyContext(context: ProviderContext): Context {
  if (typeof helpers.getCurrentSystemPrompt !== "function" ||
      typeof helpers.getCurrentTools !== "function") {
    return context as Context;
  }
  return {
    systemPrompt: helpers.getCurrentSystemPrompt(context.messages),
    tools: helpers.getCurrentTools(context.messages),
    messages: context.messages.filter((message) => (message as { role: string }).role !== "system"),
  };
}
