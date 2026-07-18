/**
 * OpenClaw agent-harness plugin skeleton.
 *
 * NOT runnable standalone — this is the real registration shape from
 * OpenClaw's plugin SDK (openclaw/plugin-sdk/agent-harness), reproduced
 * from https://docs.openclaw.ai/plugins/sdk-agent-harness for the walkthrough.
 *
 * Mental model: OpenClaw's core already resolved provider/model, auth,
 * context budget, the transcript/session file, and tool policy BEFORE a
 * harness is picked. A harness is just the low-level executor for ONE
 * prepared agent turn — it does not choose providers or replace channels.
 */

import type { AgentHarness } from "openclaw/plugin-sdk/agent-harness";
import { definePluginEntry } from "openclaw/plugin-sdk";

const myHarness: AgentHarness = {
  id: "my-harness",
  label: "My native agent harness",

  // Selection policy step 3: in "auto" mode, OpenClaw asks every
  // registered harness "do you handle this resolved provider/model?"
  supports(ctx) {
    return ctx.provider === "my-provider"
      ? { supported: true, priority: 100 }
      : { supported: false };
  },

  // The actual executor. params carries the prepared attempt: prompt,
  // tools, images, streaming callbacks (onPartialReply/onAgentEvent),
  // and params.runtimePlan (host-owned policy for tool schema
  // normalization, transcript sanitization, fallback classification).
  async runAttempt(params) {
    // Start or resume a native thread on your own runtime here, e.g. a
    // local CLI/daemon that owns its own session/resume id, streaming
    // plan/reasoning/tool events back through params.onAgentEvent.
    return await runMyNativeTurn(params);
  },
};

export default definePluginEntry({
  id: "my-native-agent",
  name: "My Native Agent",
  description: "Runs selected models through a native agent daemon.",
  register(api) {
    api.registerAgentHarness(myHarness);
  },
});

/**
 * Selection policy (core, not this plugin) — the order OpenClaw actually
 * uses to pick a harness for a turn:
 *   1. Model-scoped runtime policy wins (e.g. one model pinned to a harness).
 *   2. Provider-scoped runtime policy comes next.
 *   3. "auto" asks each registered harness's supports(ctx).
 *   4. No match -> falls back to OpenClaw's embedded runtime.
 *
 * Once a plugin harness claims a turn, OpenClaw does NOT replay that turn
 * through another runtime (avoids duplicate side effects / auth drift).
 * This is exactly how the bundled `codex` harness plugs in alongside the
 * embedded OpenClaw runtime and the `claude-cli` runtime.
 */
