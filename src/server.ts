import { DurableObject } from "cloudflare:workers";
import { Workspace, type DurableObjectStorageLike } from "@cloudflare/computer";
import { CodemodeBackend } from "@cloudflare/computer/backends/codemode";
import { createGitClient } from "@cloudflare/computer/git";
import { createGitModule } from "@cloudflare/computer/modules/git";
import {
  fauxAssistantMessage,
  fauxProvider,
  fauxText,
  fauxToolCall,
  type AssistantMessage,
  type Message,
  type TranscriptContext
} from "@earendil-works/pi-ai";
import { createModels } from "@earendil-works/pi-ai/models";
import { createRegistry, Harness } from "@earendil-works/pi-durable";
import { routeAgentRequest } from "agents";
import { PiHarness } from "agents/harness/pi";
import { Lifecycle } from "agents/lifecycle";
import { createAI } from "agents/models/pi-ai";
import { WebSockets } from "agents/websockets";
import { PiSessionSockets } from "./sockets";
import { createWorkspaceTools } from "./workspace";

const MODEL_ID = "@cf/deepseek-ai/deepseek-v4.1-flash-1017";

const PREAMBLE =
  "You are a concise playground assistant. You have a durable workspace at /workspace: read, write, edit, delete, list (ls), find and grep files there, and run JavaScript modules in it with exec, which can also use git. Paths are absolute. Use tools whenever they can answer the request, and explain their results plainly.";

function textOf(content: Message["content"] | undefined): string {
  if (content === undefined) return "";
  if (typeof content === "string") return content;
  return content
    .map((part) =>
      "text" in part && typeof part.text === "string" ? part.text : ""
    )
    .join("");
}

function createLocalFallbackProvider() {
  const faux = fauxProvider({
    models: [{ id: MODEL_ID, name: "Local Workspace Assistant (Mock AI)" }],
    tokensPerSecond: 120
  });

  const respond = (context: TranscriptContext): AssistantMessage => {
    faux.appendResponses([respond]);
    const nonSystem = context.messages.filter((m) => m.role !== "system");
    const last = nonSystem.at(-1);
    const lastUser = [...nonSystem].reverse().find((m) => m.role === "user");
    const prompt = lastUser ? textOf(lastUser.content) : "";

    if (last?.role === "toolResult") {
      if (
        last.toolName === "write" &&
        /haiku/i.test(prompt) &&
        /read it back/i.test(prompt)
      ) {
        return fauxAssistantMessage(
          [fauxToolCall("read", { path: "/workspace/haiku.txt" })],
          { stopReason: "toolUse" }
        );
      }
      const output = textOf(last.content);
      return fauxAssistantMessage([
        fauxText(
          last.isError
            ? `Tool \`${last.toolName}\` returned an error:\n\n\`\`\`\n${output}\n\`\`\``
            : `Tool \`${last.toolName}\` completed:\n\n\`\`\`\n${output}\n\`\`\``
        )
      ]);
    }

    if (/haiku/i.test(prompt) && /\/workspace\/haiku\.txt/i.test(prompt)) {
      return fauxAssistantMessage(
        [
          fauxToolCall("write", {
            path: "/workspace/haiku.txt",
            content:
              "State wakes from its sleep,\nSQLite remembers each turn,\nObjects never fade.\n"
          })
        ],
        { stopReason: "toolUse" }
      );
    }

    if (/exec/i.test(prompt) && /\/workspace/i.test(prompt)) {
      return fauxAssistantMessage(
        [
          fauxToolCall("exec", {
            command: `import { readdir, stat } from "node:fs/promises";
export default async function () {
  const entries = await readdir("/workspace").catch(() => []);
  const results = [];
  for (const name of entries) {
    const info = await stat(\`/workspace/\${name}\`);
    results.push({ name, size: info.size, isDirectory: info.isDirectory() });
  }
  return results;
}`
          })
        ],
        { stopReason: "toolUse" }
      );
    }

    if (/clone/i.test(prompt) && /Hello-World/i.test(prompt)) {
      return fauxAssistantMessage(
        [
          fauxToolCall("exec", {
            command: `import { clone, log } from "codemode:git";
export default async function () {
  await clone({ url: "https://github.com/octocat/Hello-World", dir: "/workspace/hello", depth: 5 });
  return (await log({ dir: "/workspace/hello" })).map((c) => \`\${c.oid.slice(0, 7)} \${c.message.split("\\n")[0]}\`);
}`
          })
        ],
        { stopReason: "toolUse" }
      );
    }

    return fauxAssistantMessage([
      fauxText(
        `Running in local preview mode (Cloudflare Workers AI remote binding is disabled in this environment). You asked: "${prompt}"`
      )
    ]);
  };

  faux.setResponses([respond]);
  return faux;
}

/** Playable pi session backed by one Durable Object. */
export class PiAgent extends DurableObject<Env> {
  // Workers AI and AI Gateway over the AI binding, as a pi-ai provider (when bound).
  readonly ai = this.env.AI ? createAI({ binding: this.env.AI }) : undefined;
  readonly localFaux = this.ai ? undefined : createLocalFallbackProvider();

  // A durable filesystem on the object's SQLite, beside pi's own tables.
  // `exec` runs JavaScript modules in a fresh Dynamic Worker per call, with
  // no network of its own. `git` turns on `workspace.git`, which the `codemode:git`
  // module calls in the host; `allowNetwork` lets it clone, fetch and push.
  readonly workspace = new Workspace({
    storage: this.ctx.storage as unknown as DurableObjectStorageLike,
    git: createGitClient(),
    backends: [
      new CodemodeBackend({
        loader: this.env.LOADER,
        root: "/workspace",
        access: "read-write",
        modules: { "codemode:git": createGitModule({ allowNetwork: true }) }
      })
    ]
  });
  readonly registry = createRegistry();
  readonly harness = new PiHarness({
    harness: async ({ storage, context, onWake }) => {
      // pi's own extension: the system prompt and the workspace tools.
      this.registry.install({
        name: "playground",
        sections: [{ key: "preamble", render: () => PREAMBLE, tag: false }],
        tools: createWorkspaceTools(this.workspace)
      });
      const models = createModels();
      models.setProvider(
        this.ai ? this.ai.provider : this.localFaux!.provider
      );
      return Harness.open(
        storage,
        {
          models,
          registry: this.registry,
          onWake,
          settings: {
            // pi doubles the delay before each retry: 1, 2, 4, 8 and 16 seconds,
            // so a rate-limited model gets about 30 seconds to recover.
            retry: { enabled: true, maxRetries: 5, baseDelayMs: 1000 }
          },
          onReport: (report) => console.warn("pi report", report)
        },
        context
      );
    },
    defaults: {
      model: this.ai ? this.ai(MODEL_ID) : this.localFaux!.getModel(),
      thinkingLevel: "low"
    }
  });

  // App glue, not the harness: how this app puts sessions on a socket.
  readonly sockets = new PiSessionSockets(this.harness, this.registry, (tag) =>
    this.ctx.getWebSockets(tag)
  );
  readonly webSockets = new WebSockets(this.sockets.options());
  readonly lifecycle = Lifecycle.install(this)
    .use(this.webSockets)
    .use(this.harness);

  /** Host startup, after the harness has opened pi. */
  async onStart(): Promise<void> {
    await this.sockets.reattach();
  }
}

export default {
  async fetch(request: Request, env: Env): Promise<Response> {
    if (new URL(request.url).pathname === "/api/session") {
      // A fresh session id for the client to open its WebSocket against.
      return Response.json({ session: crypto.randomUUID() });
    }
    try {
      return (
        (await routeAgentRequest(request, env, { cors: true })) ??
        new Response("Not found", { status: 404 })
      );
    } catch (error) {
      console.error("Pi playground request failed", error);
      return Response.json(
        { error: error instanceof Error ? error.message : String(error) },
        { status: 500 }
      );
    }
  }
} satisfies ExportedHandler<Env>;
