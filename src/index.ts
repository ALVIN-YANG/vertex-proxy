import { getAccessToken, loadServiceAccountKey, type ServiceAccountKey } from "./auth";
import {
  openaiToGemini,
  geminiToOpenAI,
  geminiStreamToOpenAIChunk,
  resolveImageUrls,
  type OpenAIRequest,
  type GeminiResponse,
} from "./converter";
import { handleImageGeneration, handleVideoGeneration, handleVideoStatus } from "./media";
import { checkAuth, checkRateLimit, recordRequest, recordError } from "./guard";
import { handleAdminPage, handleStatsAPI } from "./admin";
import { isClaudeModel, handleClaudeChat } from "./claude";

const PORT = Number(process.env.PORT) || 3000;
const REGION = process.env.VERTEX_REGION || "global";
const KEY_PATH = process.env.KEY_PATH || "./key.json";
const API_KEYS_COUNT = (process.env.API_KEYS || "").split(",").filter((k) => k.trim()).length;
const RATE_LIMIT = Number(process.env.RATE_LIMIT) || 60;
const CLAUDE_REGION = process.env.CLAUDE_REGION || "us-east5";

let credentials: ServiceAccountKey;

function getVertexUrl(model: string, stream: boolean): string {
  const action = stream ? "streamGenerateContent?alt=sse" : "generateContent";
  const project = credentials.project_id;

  if (REGION === "global") {
    return `https://aiplatform.googleapis.com/v1/projects/${project}/locations/global/publishers/google/models/${model}:${action}`;
  }
  return `https://${REGION}-aiplatform.googleapis.com/v1/projects/${project}/locations/${REGION}/publishers/google/models/${model}:${action}`;
}

async function callVertex(model: string, geminiBody: unknown, stream: boolean): Promise<Response> {
  const accessToken = await getAccessToken(credentials);
  return fetch(getVertexUrl(model, stream), {
    method: "POST",
    headers: {
      Authorization: `Bearer ${accessToken}`,
      "Content-Type": "application/json",
      "x-goog-user-project": credentials.project_id,
    },
    body: JSON.stringify(geminiBody),
  });
}

function errorResponse(status: number, message: string): Response {
  return Response.json({ error: { message, type: "api_error", code: status } }, { status });
}

// ---- Non-Streaming ----

async function handleNonStreaming(model: string, geminiBody: unknown, validTools?: Set<string>): Promise<Response> {
  const vertexResp = await callVertex(model, geminiBody, false);
  if (!vertexResp.ok) {
    const text = await vertexResp.text();
    return errorResponse(vertexResp.status, `Vertex AI: ${text}`);
  }
  const geminiResponse = (await vertexResp.json()) as GeminiResponse;
  return Response.json(geminiToOpenAI(geminiResponse, model, validTools));
}

// ---- Streaming ----

async function handleStreaming(model: string, geminiBody: unknown, validTools?: Set<string>): Promise<Response> {
  const vertexResp = await callVertex(model, geminiBody, true);
  if (!vertexResp.ok) {
    const text = await vertexResp.text();
    return errorResponse(vertexResp.status, `Vertex AI: ${text}`);
  }

  const id = "chatcmpl-" + crypto.randomUUID().replace(/-/g, "").slice(0, 24);
  const created = Math.floor(Date.now() / 1000);
  const encoder = new TextEncoder();

  const stream = new ReadableStream({
    async start(controller) {
      const send = (data: string) => controller.enqueue(encoder.encode(`data: ${data}\n\n`));

      send(
        JSON.stringify({
          id,
          object: "chat.completion.chunk",
          created,
          model,
          choices: [{ index: 0, delta: { role: "assistant", content: "" }, finish_reason: null }],
        }),
      );

      const reader = vertexResp.body!.getReader();
      const decoder = new TextDecoder();
      let buffer = "";
      let lastFinishReason: string | undefined;
      let hasToolCalls = false;

      try {
        while (true) {
          const { done, value } = await reader.read();
          if (done) break;

          buffer += decoder.decode(value, { stream: true });
          const lines = buffer.split("\n");
          buffer = lines.pop()!;

          for (const line of lines) {
            const trimmed = line.trim();
            if (!trimmed.startsWith("data:")) continue;
            const jsonStr = trimmed.slice(5).trim();
            if (!jsonStr || jsonStr === "[DONE]") continue;

            try {
              const geminiChunk = JSON.parse(jsonStr) as GeminiResponse;

              if (geminiChunk.candidates?.[0]?.finishReason) {
                lastFinishReason = geminiChunk.candidates[0].finishReason;
              }

              const chunk = geminiStreamToOpenAIChunk(geminiChunk, model, id, created, validTools);
              const hasContent = chunk.choices?.some(
                (c: Record<string, unknown>) =>
                  (c.delta as Record<string, unknown>)?.content ||
                  (c.delta as Record<string, unknown>)?.tool_calls ||
                  (c.delta as Record<string, unknown>)?.reasoning_content,
              );

              if (chunk.choices?.some((c: Record<string, unknown>) => (c.delta as Record<string, unknown>)?.tool_calls)) {
                hasToolCalls = true;
              }

              if (hasContent) {
                send(JSON.stringify(chunk));
              }

              if (geminiChunk.usageMetadata) {
                send(
                  JSON.stringify({
                    id,
                    object: "chat.completion.chunk",
                    created,
                    model,
                    choices: [],
                    usage: {
                      prompt_tokens: geminiChunk.usageMetadata.promptTokenCount ?? 0,
                      completion_tokens: geminiChunk.usageMetadata.candidatesTokenCount ?? 0,
                      total_tokens: geminiChunk.usageMetadata.totalTokenCount ?? 0,
                    },
                  }),
                );
              }
            } catch {
              // skip malformed JSON lines
            }
          }
        }

        let finishReason = "stop";
        if (hasToolCalls) {
          finishReason = "tool_calls";
        } else if (lastFinishReason === "MAX_TOKENS") {
          finishReason = "length";
        }

        console.log(`[res] model=${model} gemini_finish=${lastFinishReason ?? "none"} mapped_finish=${finishReason} hasToolCalls=${hasToolCalls}`);

        send(
          JSON.stringify({
            id,
            object: "chat.completion.chunk",
            created,
            model,
            choices: [
              {
                index: 0,
                delta: {},
                finish_reason: finishReason,
              },
            ],
          }),
        );
        send("[DONE]");
        controller.close();
      } catch (err) {
        controller.error(err);
      }
    },
  });

  return new Response(stream, {
    headers: {
      "Content-Type": "text/event-stream",
      "Cache-Control": "no-cache",
      Connection: "keep-alive",
      "Access-Control-Allow-Origin": "*",
    },
  });
}

// ---- Routes ----

function isMediaModel(model: string): boolean {
  return model.startsWith("imagen-") || model.startsWith("veo-");
}

async function handleChatCompletions(req: Request): Promise<Response> {
  const body = (await req.json()) as OpenAIRequest;
  const model = body.model || "gemini-2.0-flash";

  if (isMediaModel(model)) {
    const type = model.startsWith("imagen-") ? "image" : "video";
    const endpoint = type === "image" ? "/v1/images/generations" : "/v1/videos/generations";
    return errorResponse(
      400,
      `${model} is a ${type} generation model, not a chat model. Use POST ${endpoint} instead.`,
    );
  }

  recordRequest(model);

  const validTools = body.tools?.length
    ? new Set(body.tools.filter((t) => t.type === "function").map((t) => t.function.name))
    : undefined;

  if (isClaudeModel(model)) {
    return handleClaudeChat(body, credentials, CLAUDE_REGION, validTools);
  }

  const geminiBody = openaiToGemini(body);
  const actualMaxTokens = (geminiBody as any).generationConfig?.maxOutputTokens ?? "default";

  console.log(
    `[req] model=${model} stream=${!!body.stream} messages=${body.messages?.length ?? 0} tools=${body.tools?.length ?? 0} maxTokens=${actualMaxTokens}`,
  );
  await resolveImageUrls(geminiBody);

  if (body.stream) {
    return handleStreaming(model, geminiBody, validTools);
  }
  return handleNonStreaming(model, geminiBody, validTools);
}

const GEMINI_MODELS = [
  "gemini-3.1-pro-preview",
  "gemini-3.1-pro-preview-customtools",
  "gemini-2.5-pro-preview-05-06",
  "gemini-2.5-flash-preview-04-17",
  "gemini-2.0-flash",
  "gemini-2.0-flash-lite",
];
const CLAUDE_MODELS = [
  "claude-opus-4-6",
  "claude-sonnet-4-6",
  "claude-sonnet-4-5@20250929",
  "claude-opus-4-5@20251101",
  "claude-opus-4-1@20250805",
  "claude-opus-4@20250514",
  "claude-sonnet-4@20250514",
  "claude-3-7-sonnet@20250219",
  "claude-haiku-4-5@20251001",
  "claude-3-5-haiku@20241022",
  "claude-3-haiku@20240307",
];
const IMAGE_MODELS = [
  "imagen-4.0-generate-001",
  "imagen-4.0-fast-generate-001",
  "imagen-4.0-ultra-generate-001",
  "imagen-3.0-generate-002",
];
const VIDEO_MODELS = [
  "veo-3.1-generate-001",
  "veo-3.1-fast-generate-001",
  "veo-3.0-generate-001",
  "veo-3.0-fast-generate-001",
  "veo-2.0-generate-001",
];

function handleModels(): Response {
  const all = [
    ...GEMINI_MODELS.map((id) => ({ id, object: "model" as const, created: 0, owned_by: "google", type: "chat" })),
    ...CLAUDE_MODELS.map((id) => ({ id, object: "model" as const, created: 0, owned_by: "anthropic", type: "chat" })),
    ...IMAGE_MODELS.map((id) => ({ id, object: "model" as const, created: 0, owned_by: "google", type: "image" })),
    ...VIDEO_MODELS.map((id) => ({ id, object: "model" as const, created: 0, owned_by: "google", type: "video" })),
  ];
  return Response.json({ object: "list", data: all });
}

// ---- 需要鉴权的 API 路径 ----

const PROTECTED_PREFIXES = ["/v1/"];

function isProtectedPath(pathname: string): boolean {
  return PROTECTED_PREFIXES.some((p) => pathname.startsWith(p));
}

// ---- Server ----

async function main() {
  credentials = await loadServiceAccountKey(KEY_PATH);
  console.log(`Service account: ${credentials.client_email}`);
  console.log(`Project: ${credentials.project_id}`);

  const adminConfig = {
    region: REGION,
    port: PORT,
    project: credentials.project_id,
    email: credentials.client_email,
    apiKeysCount: API_KEYS_COUNT,
    rateLimit: RATE_LIMIT,
  };

  Bun.serve({
    port: PORT,
    async fetch(req) {
      const url = new URL(req.url);

      if (req.method === "OPTIONS") {
        return new Response(null, {
          headers: {
            "Access-Control-Allow-Origin": "*",
            "Access-Control-Allow-Methods": "GET, POST, OPTIONS",
            "Access-Control-Allow-Headers": "*",
          },
        });
      }

      // 管理面板（不受 API Key 保护，有自己的密码）
      if (url.pathname === "/" && req.method === "GET") {
        return handleAdminPage(req, adminConfig);
      }
      if (url.pathname === "/api/stats" && req.method === "GET") {
        return handleStatsAPI(req);
      }

      // API 路径：鉴权 + 限速
      if (isProtectedPath(url.pathname)) {
        const authErr = checkAuth(req);
        if (authErr) return authErr;

        const rateErr = checkRateLimit(req);
        if (rateErr) return rateErr;
      }

      try {
        let resp: Response | null = null;

        if (url.pathname === "/v1/chat/completions" && req.method === "POST") {
          resp = await handleChatCompletions(req);
        } else if (url.pathname === "/v1/images/generations" && req.method === "POST") {
          recordRequest((await req.clone().json().catch(() => ({}))).model || "imagen");
          resp = await handleImageGeneration(req, credentials, REGION);
        } else if (url.pathname === "/v1/videos/generations" && req.method === "POST") {
          recordRequest((await req.clone().json().catch(() => ({}))).model || "veo");
          resp = await handleVideoGeneration(req, credentials, REGION);
        } else if (url.pathname === "/v1/videos/status" && req.method === "POST") {
          resp = await handleVideoStatus(req, credentials, REGION);
        } else if (url.pathname === "/v1/models" && req.method === "GET") {
          resp = handleModels();
        }

        if (resp) {
          resp.headers.set("Access-Control-Allow-Origin", "*");
          if (!resp.ok) {
            const cloned = resp.clone();
            cloned.json().then((body: any) => {
              recordError(url.pathname, resp!.status, body?.error?.message || "unknown");
            }).catch(() => {});
          }
          return resp;
        }
        return errorResponse(404, "Not found");
      } catch (err: unknown) {
        const msg = err instanceof Error ? err.message : "Internal error";
        console.error("Error:", err);
        recordError(url.pathname, 500, msg);
        return errorResponse(500, msg);
      }
    },
  });

  console.log(`\nVertex AI proxy running at http://localhost:${PORT}`);
  console.log(`Region: ${REGION} (Claude: ${CLAUDE_REGION})`);
  console.log(`Auth: ${API_KEYS_COUNT > 0 ? `${API_KEYS_COUNT} API key(s)` : "disabled (set API_KEYS to enable)"}`);
  console.log(`Rate limit: ${RATE_LIMIT} req/min per IP`);
  console.log(`Default max tokens: auto (8192 / 65536 by model)`);
  console.log(`Admin panel: http://localhost:${PORT}/`);
}

main();
