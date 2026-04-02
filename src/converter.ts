// ---- OpenAI Types ----

export interface OpenAIMessage {
  role: "system" | "user" | "assistant" | "tool" | "developer";
  content: string | ContentPart[] | null;
  tool_calls?: ToolCall[];
  tool_call_id?: string;
  name?: string;
}

interface ContentPart {
  type: string;
  text?: string;
  image_url?: { url: string; detail?: string };
}

interface ToolCall {
  id: string;
  type: "function";
  function: { name: string; arguments: string };
}

export interface OpenAIRequest {
  model: string;
  messages: OpenAIMessage[];
  temperature?: number;
  top_p?: number;
  max_tokens?: number;
  max_completion_tokens?: number;
  stream?: boolean;
  stop?: string | string[];
  tools?: OpenAITool[];
  tool_choice?: string | { type: string; function: { name: string } };
  response_format?: { type: string; json_schema?: { schema: unknown } };
  seed?: number;
  reasoning_effort?: string;
}

interface OpenAITool {
  type: "function";
  function: { name: string; description?: string; parameters?: unknown };
}

// ---- Gemini Types ----

interface GeminiPart {
  text?: string;
  inlineData?: { mimeType: string; data: string };
  functionCall?: { name: string; args: unknown };
  functionResponse?: { name: string; response: Record<string, unknown> };
  thought?: boolean;
  thoughtSignature?: string;
}

interface GeminiContent {
  role?: string;
  parts: GeminiPart[];
}

interface GeminiRequest {
  contents: GeminiContent[];
  systemInstruction?: GeminiContent;
  generationConfig?: Record<string, unknown>;
  tools?: unknown[];
  toolConfig?: unknown;
}

export interface GeminiCandidate {
  content: GeminiContent;
  finishReason?: string;
  index: number;
}

export interface GeminiResponse {
  candidates?: GeminiCandidate[];
  usageMetadata?: {
    promptTokenCount?: number;
    candidatesTokenCount?: number;
    totalTokenCount?: number;
  };
  error?: { message?: string; code?: number };
}

// ---- Conversion: OpenAI → Gemini ----

const THOUGHT_SIGNATURE_BYPASS = "context_engineering_is_the_way_to_go";

export function openaiToGemini(request: OpenAIRequest): GeminiRequest {
  const systemParts: string[] = [];
  const contents: GeminiContent[] = [];

  for (const msg of request.messages) {
    if (msg.role === "system" || msg.role === "developer") {
      const text = typeof msg.content === "string" ? msg.content : JSON.stringify(msg.content);
      systemParts.push(text);
      continue;
    }

    if (msg.role === "tool") {
      const responseData = parseToolResponse(msg.content);
      const funcName = msg.name || msg.tool_call_id || "unknown";
      const part: GeminiPart = { functionResponse: { name: funcName, response: responseData } };

      const last = contents[contents.length - 1];
      if (last?.role === "user") {
        last.parts.push(part);
      } else {
        contents.push({ role: "user", parts: [part] });
      }
      continue;
    }

    if (msg.role === "assistant") {
      const parts: GeminiPart[] = [];
      let signatureAttached = false;
      if (msg.content) {
        const text = typeof msg.content === "string" ? msg.content : "";
        if (text) parts.push({ text });
      }
      if (msg.tool_calls) {
        for (const tc of msg.tool_calls) {
          const args = safeParseJSON(tc.function.arguments);
          const part: GeminiPart = { functionCall: { name: tc.function.name, args } };
          if (!signatureAttached) {
            part.thoughtSignature = THOUGHT_SIGNATURE_BYPASS;
            signatureAttached = true;
          }
          parts.push(part);
        }
      }
      if (!signatureAttached && parts.length > 0 && parts[0].text) {
        parts[0].thoughtSignature = THOUGHT_SIGNATURE_BYPASS;
      }
      if (parts.length > 0) {
        contents.push({ role: "model", parts });
      }
      continue;
    }

    // user message
    const parts = convertUserContent(msg.content);
    if (parts.length > 0) {
      contents.push({ role: "user", parts });
    }
  }

  const geminiRequest: GeminiRequest = { contents };

  if (systemParts.length > 0) {
    geminiRequest.systemInstruction = { parts: [{ text: systemParts.join("\n") }] };
  }

  geminiRequest.generationConfig = buildGenerationConfig(request);

  if (request.tools?.length) {
    geminiRequest.tools = [
      {
        functionDeclarations: request.tools
          .filter((t) => t.type === "function")
          .map((t) => ({
            name: t.function.name,
            description: t.function.description,
            parameters: cleanSchema(t.function.parameters),
          })),
      },
    ];
    geminiRequest.toolConfig = buildToolConfig(request.tool_choice);
  }

  return geminiRequest;
}

function parseToolResponse(content: string | ContentPart[] | null): Record<string, unknown> {
  if (typeof content !== "string") return { result: content };
  try {
    const parsed = JSON.parse(content);
    if (parsed === null || typeof parsed !== "object" || Array.isArray(parsed)) {
      return { result: parsed };
    }
    return parsed as Record<string, unknown>;
  } catch {
    return { result: content };
  }
}

function safeParseJSON(str: string): unknown {
  try {
    return JSON.parse(str);
  } catch {
    return {};
  }
}

/**
 * 从文本中提取 markdown 内嵌图片 ![alt](data:mime;base64,xxx) 和 ![alt](http...)
 * 参照 new-api 的 relay-gemini.go 中的 markdown 图片解析逻辑
 */
function extractMarkdownImages(text: string): GeminiPart[] {
  const parts: GeminiPart[] = [];
  let remaining = text;

  while (remaining.length > 0) {
    const startIdx = remaining.indexOf("![");
    if (startIdx === -1) {
      if (remaining.trim()) parts.push({ text: remaining });
      break;
    }

    const bracketIdx = remaining.indexOf("](", startIdx);
    if (bracketIdx === -1) {
      if (remaining.trim()) parts.push({ text: remaining });
      break;
    }

    const closeIdx = remaining.indexOf(")", bracketIdx + 2);
    if (closeIdx === -1) {
      if (remaining.trim()) parts.push({ text: remaining });
      break;
    }

    // 图片前的文本
    const textBefore = remaining.slice(0, startIdx);
    if (textBefore.trim()) parts.push({ text: textBefore });

    const dataUrl = remaining.slice(bracketIdx + 2, closeIdx);

    // data:mime;base64,xxx
    const dataMatch = dataUrl.match(/^data:([^;]+);base64,(.+)$/);
    if (dataMatch) {
      parts.push({ inlineData: { mimeType: dataMatch[1], data: dataMatch[2] } });
    } else if (dataUrl.startsWith("http://") || dataUrl.startsWith("https://")) {
      parts.push({ _pendingUrl: dataUrl } as unknown as GeminiPart);
    }

    remaining = remaining.slice(closeIdx + 1);
  }

  return parts;
}

function hasMarkdownImage(text: string): boolean {
  return text.includes("![") && (text.includes("](data:") || text.includes("](http"));
}

function convertUserContent(content: string | ContentPart[] | null): GeminiPart[] {
  if (!content) return [];

  // 纯字符串：检查是否包含 markdown 内嵌图片
  if (typeof content === "string") {
    if (hasMarkdownImage(content)) {
      return extractMarkdownImages(content);
    }
    return [{ text: content }];
  }

  const parts: GeminiPart[] = [];
  for (const item of content) {
    if (item.type === "text" && item.text) {
      // 文本部分也可能包含 markdown 内嵌图片
      if (hasMarkdownImage(item.text)) {
        parts.push(...extractMarkdownImages(item.text));
      } else {
        parts.push({ text: item.text });
      }
    } else if (item.type === "image_url" && item.image_url?.url) {
      const url = item.image_url.url;
      const dataMatch = url.match(/^data:([^;]+);base64,(.+)$/);
      if (dataMatch) {
        parts.push({ inlineData: { mimeType: dataMatch[1], data: dataMatch[2] } });
      } else if (url.startsWith("http://") || url.startsWith("https://")) {
        parts.push({ _pendingUrl: url } as unknown as GeminiPart);
      }
    }
  }
  return parts;
}

const MIME_BY_EXT: Record<string, string> = {
  ".png": "image/png",
  ".jpg": "image/jpeg",
  ".jpeg": "image/jpeg",
  ".gif": "image/gif",
  ".webp": "image/webp",
  ".heic": "image/heic",
  ".heif": "image/heif",
  ".bmp": "image/bmp",
  ".svg": "image/svg+xml",
};

function guessMimeType(url: string, contentType?: string | null): string {
  if (contentType && contentType !== "application/octet-stream") return contentType.split(";")[0].trim();
  const ext = url.match(/\.(\w+)(?:\?|$)/)?.[0]?.toLowerCase() ?? "";
  return MIME_BY_EXT[ext] || "image/png";
}

/**
 * 下载所有带 _pendingUrl 标记的图片，转为 inlineData。
 * 在发送请求到 Vertex AI 之前调用。
 */
export async function resolveImageUrls(geminiBody: unknown): Promise<void> {
  if (!geminiBody || typeof geminiBody !== "object") return;
  const body = geminiBody as { contents?: Array<{ parts?: unknown[] }> };
  if (!body.contents) return;

  const tasks: Promise<void>[] = [];

  for (const content of body.contents) {
    if (!content.parts) continue;
    for (let i = 0; i < content.parts.length; i++) {
      const part = content.parts[i] as Record<string, unknown>;
      if (typeof part._pendingUrl === "string") {
        const url = part._pendingUrl as string;
        const idx = i;
        const partsRef = content.parts;
        tasks.push(
          (async () => {
            try {
              const resp = await fetch(url);
              if (!resp.ok) return;
              const buffer = await resp.arrayBuffer();
              const base64 = Buffer.from(buffer).toString("base64");
              const mimeType = guessMimeType(url, resp.headers.get("content-type"));
              partsRef[idx] = { inlineData: { mimeType, data: base64 } };
            } catch {
              partsRef[idx] = { text: `[Image: ${url}]` };
            }
          })(),
        );
      }
    }
  }

  await Promise.all(tasks);
}

function isThinkingModel(model: string): boolean {
  return /(?:2\.5|3\.\d)/.test(model);
}

function getDefaultMaxOutputTokens(model: string): number {
  if (isThinkingModel(model)) return 65536;
  return 8192;
}

const REASONING_EFFORT_TO_BUDGET: Record<string, number> = {
  none: 0,
  off: 0,
  low: 2048,
  medium: 8192,
  high: 32768,
};

function buildThinkingConfig(request: OpenAIRequest): Record<string, unknown> | undefined {
  if (request.reasoning_effort) {
    const effort = request.reasoning_effort.toLowerCase();
    const budget = REASONING_EFFORT_TO_BUDGET[effort];
    if (budget !== undefined) {
      return { thinkingBudget: budget };
    }
    const parsed = Number(effort);
    if (!isNaN(parsed) && parsed >= 0) {
      return { thinkingBudget: parsed };
    }
  }
  return undefined;
}

function buildGenerationConfig(request: OpenAIRequest): Record<string, unknown> | undefined {
  const config: Record<string, unknown> = {};

  if (request.temperature !== undefined) config.temperature = request.temperature;
  if (request.top_p !== undefined) config.topP = request.top_p;
  if (request.max_tokens !== undefined) config.maxOutputTokens = request.max_tokens;
  if (request.max_completion_tokens !== undefined) config.maxOutputTokens = request.max_completion_tokens;
  if (request.seed !== undefined) config.seed = Math.floor(request.seed);

  if (config.maxOutputTokens === undefined) {
    config.maxOutputTokens = getDefaultMaxOutputTokens(request.model || "");
  }

  const thinkingConfig = buildThinkingConfig(request);
  if (thinkingConfig) {
    config.thinkingConfig = thinkingConfig;
  }

  if (request.stop) {
    config.stopSequences = Array.isArray(request.stop) ? request.stop : [request.stop];
  }

  if (request.response_format) {
    const fmt = request.response_format;
    if (fmt.type === "json_object" || fmt.type === "json_schema") {
      config.responseMimeType = "application/json";
      if (fmt.json_schema?.schema) {
        config.responseSchema = cleanSchema(fmt.json_schema.schema);
      }
    }
  }

  return Object.keys(config).length > 0 ? config : undefined;
}

// Gemini 支持的 OpenAPI Schema 字段白名单（参考 new-api geminiOpenAPISchemaAllowedFields）
const GEMINI_ALLOWED_FIELDS = new Set([
  "anyOf",
  "description",
  "enum",
  "example",
  "format",
  "items",
  "maxItems",
  "maxLength",
  "maxProperties",
  "maximum",
  "minItems",
  "minLength",
  "minProperties",
  "minimum",
  "nullable",
  "pattern",
  "properties",
  "propertyOrdering",
  "required",
  "type",
]);

type SchemaObj = Record<string, unknown>;

/**
 * 清理 JSON Schema 使其兼容 Vertex AI Gemini API：
 * 1. 从顶层提取 $defs/definitions
 * 2. 递归内联解析所有 $ref 引用
 * 3. 仅保留白名单字段
 * 4. 规范化 type 值（小写 → 大写）并处理 nullable
 */
function cleanSchema(schema: unknown): unknown {
  if (!schema || typeof schema !== "object") return schema;
  const root = schema as SchemaObj;
  const defs = extractDefs(root);
  return cleanNode(root, defs, 0);
}

function extractDefs(root: SchemaObj): SchemaObj {
  const defs: SchemaObj = {};
  for (const key of ["$defs", "definitions"]) {
    const d = root[key];
    if (d && typeof d === "object" && !Array.isArray(d)) {
      Object.assign(defs, d as SchemaObj);
    }
  }
  return defs;
}

function resolveRef(ref: string, defs: SchemaObj): unknown {
  const match = ref.match(/^#\/(?:\$defs|definitions)\/(.+)$/);
  return match ? defs[match[1]] : undefined;
}

const MAX_SCHEMA_DEPTH = 64;

function cleanNode(node: unknown, defs: SchemaObj, depth: number): unknown {
  if (!node || typeof node !== "object") return node;
  if (depth >= MAX_SCHEMA_DEPTH) return undefined;

  if (Array.isArray(node)) {
    return node.map((item) => cleanNode(item, defs, depth + 1));
  }

  let obj = node as SchemaObj;

  // 解析 $ref 引用并内联
  if (typeof obj["$ref"] === "string") {
    const resolved = resolveRef(obj["$ref"], defs);
    if (resolved && typeof resolved === "object") {
      const merged = { ...(resolved as SchemaObj) };
      if (obj["description"]) merged["description"] = obj["description"];
      return cleanNode(merged, defs, depth);
    }
    // $ref 无法解析时，去掉 $ref 继续处理剩余字段
    const { $ref: _, ...rest } = obj;
    obj = rest;
  }

  // 白名单过滤：仅保留 Gemini 支持的字段
  const cleaned: SchemaObj = {};
  for (const [key, value] of Object.entries(obj)) {
    if (GEMINI_ALLOWED_FIELDS.has(key)) {
      cleaned[key] = value;
    }
  }

  // 规范化 type 和 nullable
  normalizeType(cleaned);

  // 递归清理 properties
  if (cleaned["properties"] && typeof cleaned["properties"] === "object" && !Array.isArray(cleaned["properties"])) {
    const props = cleaned["properties"] as SchemaObj;
    const cleanedProps: SchemaObj = {};
    for (const [name, val] of Object.entries(props)) {
      cleanedProps[name] = cleanNode(val, defs, depth + 1);
    }
    cleaned["properties"] = cleanedProps;
  }

  // 递归清理 items
  if (cleaned["items"]) {
    if (typeof cleaned["items"] === "object" && !Array.isArray(cleaned["items"])) {
      cleaned["items"] = cleanNode(cleaned["items"], defs, depth + 1);
    } else if (Array.isArray(cleaned["items"]) && cleaned["items"].length > 0) {
      // Gemini 不支持 tuple-style items，取第一个
      cleaned["items"] = cleanNode(cleaned["items"][0], defs, depth + 1);
    }
  }

  // 处理 anyOf：常见模式 anyOf: [{actualType}, {type:"null"}] → 扁平化为 nullable
  if (Array.isArray(cleaned["anyOf"])) {
    const variants = (cleaned["anyOf"] as unknown[]).map((item) => cleanNode(item, defs, depth + 1));
    const nonNull = variants.filter(
      (v) => v && typeof v === "object" && !((v as SchemaObj)["nullable"] === true && !("type" in (v as SchemaObj))),
    );
    const hasNull = variants.some(
      (v) => v && typeof v === "object" && ((v as SchemaObj)["type"] === undefined && (v as SchemaObj)["nullable"] === true),
    );

    if (nonNull.length === 1 && hasNull) {
      // anyOf: [{realType}, {type:null}] → 把 realType 合并进来 + nullable
      const resolved = nonNull[0] as SchemaObj;
      for (const [k, v] of Object.entries(resolved)) {
        cleaned[k] = v;
      }
      cleaned["nullable"] = true;
      delete cleaned["anyOf"];
    } else if (nonNull.length === 1 && variants.length === 1) {
      // anyOf 只有一个元素，直接展开
      const resolved = nonNull[0] as SchemaObj;
      for (const [k, v] of Object.entries(resolved)) {
        cleaned[k] = v;
      }
      delete cleaned["anyOf"];
    } else {
      cleaned["anyOf"] = variants;
    }
  }

  return cleaned;
}

function normalizeType(schema: SchemaObj): void {
  const rawType = schema["type"];
  if (rawType === undefined || rawType === null) return;

  const normalizeOne = (t: string): { value: string; isNull: boolean } => {
    switch (t.toLowerCase().trim()) {
      case "object": return { value: "OBJECT", isNull: false };
      case "array": return { value: "ARRAY", isNull: false };
      case "string": return { value: "STRING", isNull: false };
      case "integer": return { value: "INTEGER", isNull: false };
      case "number": return { value: "NUMBER", isNull: false };
      case "boolean": return { value: "BOOLEAN", isNull: false };
      case "null": return { value: "", isNull: true };
      default: return { value: t, isNull: false };
    }
  };

  if (typeof rawType === "string") {
    const { value, isNull } = normalizeOne(rawType);
    if (isNull) {
      schema["nullable"] = true;
      delete schema["type"];
    } else {
      schema["type"] = value;
    }
  } else if (Array.isArray(rawType)) {
    // ["string", "null"] → type: STRING, nullable: true
    let chosen = "";
    let nullable = false;
    for (const item of rawType) {
      if (typeof item === "string") {
        const { value, isNull } = normalizeOne(item);
        if (isNull) { nullable = true; continue; }
        if (!chosen) chosen = value;
      }
    }
    if (nullable) schema["nullable"] = true;
    if (chosen) { schema["type"] = chosen; } else { delete schema["type"]; }
  }
}

function buildToolConfig(toolChoice: OpenAIRequest["tool_choice"]): unknown | undefined {
  if (!toolChoice) return undefined;
  if (toolChoice === "none") return { functionCallingConfig: { mode: "NONE" } };
  if (toolChoice === "auto") return { functionCallingConfig: { mode: "AUTO" } };
  if (toolChoice === "required") return { functionCallingConfig: { mode: "ANY" } };
  if (typeof toolChoice === "object" && toolChoice.function?.name) {
    return {
      functionCallingConfig: {
        mode: "ANY",
        allowedFunctionNames: [toolChoice.function.name],
      },
    };
  }
  return undefined;
}

// ---- Conversion: Gemini → OpenAI (Non-streaming) ----

function mapFinishReason(reason?: string): string {
  switch (reason) {
    case "STOP":
      return "stop";
    case "MAX_TOKENS":
      return "length";
    case "SAFETY":
    case "RECITATION":
      return "content_filter";
    default:
      return "stop";
  }
}

function generateId(): string {
  return "chatcmpl-" + crypto.randomUUID().replace(/-/g, "").slice(0, 24);
}

function convertCandidateToChoice(candidate: GeminiCandidate, index: number, validTools?: Set<string>) {
  const message: Record<string, unknown> = { role: "assistant", content: null };
  let finishReason = mapFinishReason(candidate.finishReason);

  if (candidate.content?.parts) {
    const texts: string[] = [];
    const toolCalls: unknown[] = [];

    for (const part of candidate.content.parts) {
      if (part.functionCall) {
        if (validTools && !validTools.has(part.functionCall.name)) {
          console.warn(`[filter] dropped hallucinated tool call: ${part.functionCall.name}`);
          continue;
        }
        toolCalls.push({
          id: `call_${crypto.randomUUID().replace(/-/g, "").slice(0, 24)}`,
          type: "function",
          function: {
            name: part.functionCall.name,
            arguments: JSON.stringify(part.functionCall.args ?? {}),
          },
        });
      } else if (part.thought) {
        message.reasoning_content = part.text;
      } else if (part.text !== undefined) {
        texts.push(part.text);
      }
    }

    if (texts.length > 0) message.content = texts.join("");
    if (toolCalls.length > 0) {
      message.tool_calls = toolCalls;
      finishReason = "tool_calls";
    }
  }

  return { index: candidate.index ?? index, message, finish_reason: finishReason };
}

export function geminiToOpenAI(geminiResponse: GeminiResponse, model: string, validTools?: Set<string>) {
  if (geminiResponse.error) {
    return {
      error: {
        message: geminiResponse.error.message ?? "Vertex AI error",
        type: "api_error",
        code: geminiResponse.error.code ?? 500,
      },
    };
  }

  const choices = (geminiResponse.candidates ?? []).map((c, i) => convertCandidateToChoice(c, i, validTools));

  const usage = geminiResponse.usageMetadata
    ? {
        prompt_tokens: geminiResponse.usageMetadata.promptTokenCount ?? 0,
        completion_tokens: geminiResponse.usageMetadata.candidatesTokenCount ?? 0,
        total_tokens: geminiResponse.usageMetadata.totalTokenCount ?? 0,
      }
    : undefined;

  return {
    id: generateId(),
    object: "chat.completion",
    created: Math.floor(Date.now() / 1000),
    model,
    choices,
    usage,
  };
}

// ---- Conversion: Gemini → OpenAI (Streaming) ----

export function geminiStreamToOpenAIChunk(
  geminiResponse: GeminiResponse,
  model: string,
  id: string,
  created: number,
  validTools?: Set<string>,
) {
  if (geminiResponse.error) {
    return {
      error: {
        message: geminiResponse.error.message ?? "Vertex AI error",
        type: "api_error",
        code: geminiResponse.error.code ?? 500,
      },
    };
  }

  const choices = (geminiResponse.candidates ?? []).map((candidate, i) => {
    const delta: Record<string, unknown> = {};

    if (candidate.content?.parts) {
      const texts: string[] = [];
      const toolCalls: unknown[] = [];

      for (const part of candidate.content.parts) {
        if (part.functionCall) {
          if (validTools && !validTools.has(part.functionCall.name)) {
            console.warn(`[filter] dropped hallucinated tool call: ${part.functionCall.name}`);
            continue;
          }
          toolCalls.push({
            id: `call_${crypto.randomUUID().replace(/-/g, "").slice(0, 24)}`,
            type: "function",
            function: {
              name: part.functionCall.name,
              arguments: JSON.stringify(part.functionCall.args ?? {}),
            },
            index: toolCalls.length,
          });
        } else if (part.thought) {
          delta.reasoning_content = part.text;
        } else if (part.text !== undefined) {
          texts.push(part.text);
        }
      }

      if (texts.length > 0) delta.content = texts.join("");
      if (toolCalls.length > 0) delta.tool_calls = toolCalls;
    }

    return { index: candidate.index ?? i, delta, finish_reason: null };
  });

  return { id, object: "chat.completion.chunk", created, model, choices };
}
