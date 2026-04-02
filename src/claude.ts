import { getAccessToken, type ServiceAccountKey } from "./auth";
import type { OpenAIRequest, OpenAIMessage } from "./converter";

// ---- Types ----

interface AnthropicContentBlock {
  type: string;
  text?: string;
  id?: string;
  name?: string;
  input?: unknown;
  thinking?: string;
  source?: { type: string; media_type: string; data: string };
  tool_use_id?: string;
  content?: string | AnthropicContentBlock[];
}

interface AnthropicMessage {
  role: "user" | "assistant";
  content: string | AnthropicContentBlock[];
}

interface AnthropicTool {
  name: string;
  description?: string;
  input_schema: unknown;
}

interface AnthropicRequest {
  anthropic_version: string;
  messages: AnthropicMessage[];
  system?: string;
  max_tokens: number;
  temperature?: number;
  top_p?: number;
  stop_sequences?: string[];
  stream?: boolean;
  tools?: AnthropicTool[];
  tool_choice?: unknown;
  thinking?: { type: string; budget_tokens: number };
}

interface AnthropicResponse {
  id: string;
  type: string;
  role: string;
  content: AnthropicContentBlock[];
  model: string;
  stop_reason: string | null;
  usage?: { input_tokens?: number; output_tokens?: number };
  error?: { type: string; message: string };
}

// ---- Detection ----

export function isClaudeModel(model: string): boolean {
  return model.startsWith("claude-");
}

// ---- Vertex AI URL ----

function getClaudeVertexUrl(
  model: string,
  stream: boolean,
  credentials: ServiceAccountKey,
  region: string,
): string {
  const project = credentials.project_id;
  const action = stream ? "streamRawPredict" : "rawPredict";
  const host =
    region === "global"
      ? "aiplatform.googleapis.com"
      : `${region}-aiplatform.googleapis.com`;
  return `https://${host}/v1/projects/${project}/locations/${region}/publishers/anthropic/models/${model}:${action}`;
}

// ---- Request Conversion: OpenAI → Anthropic ----

function convertMessages(messages: OpenAIMessage[]): {
  system: string | undefined;
  anthropicMessages: AnthropicMessage[];
} {
  const systemParts: string[] = [];
  const result: AnthropicMessage[] = [];

  for (const msg of messages) {
    if (msg.role === "system" || msg.role === "developer") {
      const text =
        typeof msg.content === "string"
          ? msg.content
          : JSON.stringify(msg.content);
      systemParts.push(text);
      continue;
    }

    if (msg.role === "assistant") {
      const blocks: AnthropicContentBlock[] = [];
      if (msg.content) {
        const text =
          typeof msg.content === "string" ? msg.content : "";
        if (text) blocks.push({ type: "text", text });
      }
      if (msg.tool_calls) {
        for (const tc of msg.tool_calls) {
          let input: unknown = {};
          try {
            input = JSON.parse(tc.function.arguments);
          } catch {}
          blocks.push({
            type: "tool_use",
            id: tc.id,
            name: tc.function.name,
            input,
          });
        }
      }
      if (blocks.length > 0) {
        result.push({ role: "assistant", content: blocks });
      }
      continue;
    }

    if (msg.role === "tool") {
      const toolResult: AnthropicContentBlock = {
        type: "tool_result",
        tool_use_id: msg.tool_call_id || "",
        content: typeof msg.content === "string" ? msg.content : JSON.stringify(msg.content),
      };

      const last = result[result.length - 1];
      if (last?.role === "user" && Array.isArray(last.content)) {
        (last.content as AnthropicContentBlock[]).push(toolResult);
      } else {
        result.push({ role: "user", content: [toolResult] });
      }
      continue;
    }

    // user message
    const content = convertUserContent(msg.content);
    if (content) {
      result.push({ role: "user", content });
    }
  }

  return {
    system: systemParts.length > 0 ? systemParts.join("\n") : undefined,
    anthropicMessages: result,
  };
}

function convertUserContent(
  content: OpenAIMessage["content"],
): string | AnthropicContentBlock[] {
  if (!content) return "";
  if (typeof content === "string") return content;

  const blocks: AnthropicContentBlock[] = [];
  for (const part of content) {
    if (part.type === "text" && part.text) {
      blocks.push({ type: "text", text: part.text });
    } else if (part.type === "image_url" && part.image_url?.url) {
      const url = part.image_url.url;
      const dataMatch = url.match(/^data:([^;]+);base64,(.+)$/);
      if (dataMatch) {
        blocks.push({
          type: "image",
          source: {
            type: "base64",
            media_type: dataMatch[1],
            data: dataMatch[2],
          },
        });
      }
    }
  }
  return blocks.length > 0 ? blocks : "";
}

function convertTools(request: OpenAIRequest): AnthropicTool[] | undefined {
  if (!request.tools?.length) return undefined;
  return request.tools
    .filter((t) => t.type === "function")
    .map((t) => ({
      name: t.function.name,
      description: t.function.description,
      input_schema: t.function.parameters ?? { type: "object", properties: {} },
    }));
}

function convertToolChoice(
  choice: OpenAIRequest["tool_choice"],
): unknown | undefined {
  if (!choice) return undefined;
  if (choice === "auto") return { type: "auto" };
  if (choice === "none") return undefined;
  if (choice === "required") return { type: "any" };
  if (typeof choice === "object" && choice.function?.name) {
    return { type: "tool", name: choice.function.name };
  }
  return undefined;
}

const REASONING_EFFORT_TO_BUDGET: Record<string, number> = {
  low: 2048,
  medium: 8192,
  high: 32768,
};

function openaiToAnthropic(request: OpenAIRequest): AnthropicRequest {
  const { system, anthropicMessages } = convertMessages(request.messages);

  const maxTokens =
    request.max_completion_tokens ??
    request.max_tokens ??
    16384;

  const body: AnthropicRequest = {
    anthropic_version: "vertex-2023-10-16",
    messages: anthropicMessages,
    max_tokens: maxTokens,
  };

  if (system) body.system = system;
  if (request.temperature !== undefined) body.temperature = request.temperature;
  if (request.top_p !== undefined) body.top_p = request.top_p;
  if (request.stop) {
    body.stop_sequences = Array.isArray(request.stop)
      ? request.stop
      : [request.stop];
  }

  const tools = convertTools(request);
  if (tools) {
    body.tools = tools;
    const toolChoice = convertToolChoice(request.tool_choice);
    if (toolChoice) body.tool_choice = toolChoice;
  }

  if (request.reasoning_effort) {
    const effort = request.reasoning_effort.toLowerCase();
    const budget = REASONING_EFFORT_TO_BUDGET[effort];
    if (budget !== undefined) {
      body.thinking = { type: "enabled", budget_tokens: budget };
    } else {
      const parsed = Number(effort);
      if (!isNaN(parsed) && parsed > 0) {
        body.thinking = { type: "enabled", budget_tokens: parsed };
      }
    }
  }

  return body;
}

// ---- Response Conversion: Anthropic → OpenAI (Non-streaming) ----

function mapStopReason(reason: string | null): string {
  switch (reason) {
    case "end_turn":
      return "stop";
    case "max_tokens":
      return "length";
    case "tool_use":
      return "tool_calls";
    case "stop_sequence":
      return "stop";
    default:
      return "stop";
  }
}

function generateId(): string {
  return "chatcmpl-" + crypto.randomUUID().replace(/-/g, "").slice(0, 24);
}

function anthropicToOpenAI(
  response: AnthropicResponse,
  model: string,
  validTools?: Set<string>,
) {
  if (response.error) {
    return {
      error: {
        message: response.error.message,
        type: "api_error",
        code: 500,
      },
    };
  }

  const message: Record<string, unknown> = { role: "assistant", content: null };
  const texts: string[] = [];
  const toolCalls: unknown[] = [];

  for (const block of response.content ?? []) {
    if (block.type === "text" && block.text) {
      texts.push(block.text);
    } else if (block.type === "thinking" && block.thinking) {
      message.reasoning_content = block.thinking;
    } else if (block.type === "tool_use") {
      if (validTools && block.name && !validTools.has(block.name)) {
        console.warn(`[filter] dropped hallucinated tool call: ${block.name}`);
        continue;
      }
      toolCalls.push({
        id: block.id || `call_${crypto.randomUUID().replace(/-/g, "").slice(0, 24)}`,
        type: "function",
        function: {
          name: block.name,
          arguments: JSON.stringify(block.input ?? {}),
        },
      });
    }
  }

  if (texts.length > 0) message.content = texts.join("");
  let finishReason = mapStopReason(response.stop_reason);
  if (toolCalls.length > 0) {
    message.tool_calls = toolCalls;
    finishReason = "tool_calls";
  }

  const usage = response.usage
    ? {
        prompt_tokens: response.usage.input_tokens ?? 0,
        completion_tokens: response.usage.output_tokens ?? 0,
        total_tokens:
          (response.usage.input_tokens ?? 0) +
          (response.usage.output_tokens ?? 0),
      }
    : undefined;

  return {
    id: generateId(),
    object: "chat.completion",
    created: Math.floor(Date.now() / 1000),
    model,
    choices: [{ index: 0, message, finish_reason: finishReason }],
    usage,
  };
}

// ---- Streaming: Anthropic SSE → OpenAI SSE ----

function handleClaudeStream(
  vertexResp: Response,
  model: string,
  validTools?: Set<string>,
): Response {
  const id = generateId();
  const created = Math.floor(Date.now() / 1000);
  const encoder = new TextEncoder();

  const toolCallIndexMap = new Map<number, number>();
  let nextToolCallIndex = 0;
  const blockTypes = new Map<number, string>();

  const stream = new ReadableStream({
    async start(controller) {
      const send = (data: string) =>
        controller.enqueue(encoder.encode(`data: ${data}\n\n`));

      send(
        JSON.stringify({
          id,
          object: "chat.completion.chunk",
          created,
          model,
          choices: [
            {
              index: 0,
              delta: { role: "assistant", content: "" },
              finish_reason: null,
            },
          ],
        }),
      );

      const reader = vertexResp.body!.getReader();
      const decoder = new TextDecoder();
      let buffer = "";
      let inputTokens = 0;
      let outputTokens = 0;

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
              const event = JSON.parse(jsonStr);
              const chunk = processAnthropicEvent(
                event,
                id,
                created,
                model,
                validTools,
                blockTypes,
                toolCallIndexMap,
                () => nextToolCallIndex++,
              );

              if (event.type === "message_start" && event.message?.usage) {
                inputTokens = event.message.usage.input_tokens ?? 0;
              }
              if (event.type === "message_delta" && event.usage) {
                outputTokens = event.usage.output_tokens ?? 0;
              }

              if (chunk) send(JSON.stringify(chunk));
            } catch {}
          }
        }

        if (inputTokens || outputTokens) {
          send(
            JSON.stringify({
              id,
              object: "chat.completion.chunk",
              created,
              model,
              choices: [],
              usage: {
                prompt_tokens: inputTokens,
                completion_tokens: outputTokens,
                total_tokens: inputTokens + outputTokens,
              },
            }),
          );
        }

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

function processAnthropicEvent(
  event: Record<string, unknown>,
  id: string,
  created: number,
  model: string,
  validTools: Set<string> | undefined,
  blockTypes: Map<number, string>,
  toolCallIndexMap: Map<number, number>,
  nextToolCallIndex: () => number,
): unknown | null {
  const type = event.type as string;

  if (type === "content_block_start") {
    const index = event.index as number;
    const block = event.content_block as Record<string, unknown>;
    const blockType = block?.type as string;
    blockTypes.set(index, blockType);

    if (blockType === "tool_use") {
      const name = block.name as string;
      if (validTools && !validTools.has(name)) {
        console.warn(`[filter] dropped hallucinated tool call: ${name}`);
        return null;
      }
      const tcIdx = nextToolCallIndex();
      toolCallIndexMap.set(index, tcIdx);
      return {
        id,
        object: "chat.completion.chunk",
        created,
        model,
        choices: [
          {
            index: 0,
            delta: {
              tool_calls: [
                {
                  index: tcIdx,
                  id: block.id as string,
                  type: "function",
                  function: { name, arguments: "" },
                },
              ],
            },
            finish_reason: null,
          },
        ],
      };
    }
    return null;
  }

  if (type === "content_block_delta") {
    const blockIndex = event.index as number;
    const delta = event.delta as Record<string, unknown>;
    const deltaType = delta?.type as string;

    if (deltaType === "text_delta") {
      return {
        id,
        object: "chat.completion.chunk",
        created,
        model,
        choices: [
          {
            index: 0,
            delta: { content: delta.text as string },
            finish_reason: null,
          },
        ],
      };
    }

    if (deltaType === "thinking_delta") {
      return {
        id,
        object: "chat.completion.chunk",
        created,
        model,
        choices: [
          {
            index: 0,
            delta: { reasoning_content: delta.thinking as string },
            finish_reason: null,
          },
        ],
      };
    }

    if (deltaType === "input_json_delta") {
      const tcIdx = toolCallIndexMap.get(blockIndex);
      if (tcIdx === undefined) return null;
      return {
        id,
        object: "chat.completion.chunk",
        created,
        model,
        choices: [
          {
            index: 0,
            delta: {
              tool_calls: [
                {
                  index: tcIdx,
                  function: { arguments: delta.partial_json as string },
                },
              ],
            },
            finish_reason: null,
          },
        ],
      };
    }

    return null;
  }

  if (type === "message_delta") {
    const delta = event.delta as Record<string, unknown>;
    const stopReason = (delta?.stop_reason as string) ?? null;
    return {
      id,
      object: "chat.completion.chunk",
      created,
      model,
      choices: [
        {
          index: 0,
          delta: {},
          finish_reason: mapStopReason(stopReason),
        },
      ],
    };
  }

  return null;
}

// ---- Main Handler ----

function errorResponse(status: number, message: string): Response {
  return Response.json(
    { error: { message, type: "api_error", code: status } },
    { status },
  );
}

export async function handleClaudeChat(
  request: OpenAIRequest,
  credentials: ServiceAccountKey,
  region: string,
  validTools?: Set<string>,
): Promise<Response> {
  const model = request.model;
  const isStream = !!request.stream;
  const anthropicBody = openaiToAnthropic(request);

  const accessToken = await getAccessToken(credentials);
  const url = getClaudeVertexUrl(model, isStream, credentials, region);

  if (isStream) anthropicBody.stream = true;

  console.log(
    `[req:claude] model=${model} stream=${isStream} messages=${request.messages?.length ?? 0} tools=${request.tools?.length ?? 0} maxTokens=${anthropicBody.max_tokens}`,
  );

  const vertexResp = await fetch(url, {
    method: "POST",
    headers: {
      Authorization: `Bearer ${accessToken}`,
      "Content-Type": "application/json",
    },
    body: JSON.stringify(anthropicBody),
  });

  if (!vertexResp.ok) {
    const text = await vertexResp.text();
    console.error(`[err:claude] ${vertexResp.status}: ${text}`);
    return errorResponse(vertexResp.status, `Vertex AI (Claude): ${text}`);
  }

  if (isStream) {
    return handleClaudeStream(vertexResp, model, validTools);
  }

  const response = (await vertexResp.json()) as AnthropicResponse;
  return Response.json(anthropicToOpenAI(response, model, validTools));
}
