import { getAccessToken, type ServiceAccountKey } from "./auth";

// ---- Imagen: 图片生成 ----

interface OpenAIImageRequest {
  model?: string;
  prompt: string;
  n?: number;
  size?: string;
  response_format?: "url" | "b64_json";
  quality?: string;
}

const SIZE_TO_ASPECT: Record<string, string> = {
  "1024x1024": "1:1",
  "1024x1792": "9:16",
  "1792x1024": "16:9",
  "512x512": "1:1",
  "256x256": "1:1",
  "1024x768": "4:3",
  "768x1024": "3:4",
};

function mediaRegion(region: string): string {
  // Imagen/Veo 不支持 global 端点，回退到 us-central1
  return region === "global" ? "us-central1" : region;
}

function getImagenUrl(credentials: ServiceAccountKey, model: string, region: string): string {
  const loc = mediaRegion(region);
  return `https://${loc}-aiplatform.googleapis.com/v1/projects/${credentials.project_id}/locations/${loc}/publishers/google/models/${model}:predict`;
}

export async function handleImageGeneration(
  req: Request,
  credentials: ServiceAccountKey,
  region: string,
): Promise<Response> {
  const body = (await req.json()) as OpenAIImageRequest;
  const model = body.model || "imagen-4.0-generate-001";
  const aspectRatio = SIZE_TO_ASPECT[body.size || ""] || "1:1";

  console.log(`[img] model=${model} prompt="${body.prompt.slice(0, 60)}..." n=${body.n ?? 1}`);

  const imagenBody = {
    instances: [{ prompt: body.prompt }],
    parameters: {
      sampleCount: body.n ?? 1,
      aspectRatio,
      language: "auto",
      safetySetting: "block_medium_and_above",
      personGeneration: "allow_adult",
    },
  };

  const accessToken = await getAccessToken(credentials);
  const url = getImagenUrl(credentials, model, region);

  const resp = await fetch(url, {
    method: "POST",
    headers: {
      Authorization: `Bearer ${accessToken}`,
      "Content-Type": "application/json",
      "x-goog-user-project": credentials.project_id,
    },
    body: JSON.stringify(imagenBody),
  });

  if (!resp.ok) {
    const text = await resp.text();
    return Response.json(
      { error: { message: `Imagen: ${text}`, type: "api_error", code: resp.status } },
      { status: resp.status },
    );
  }

  const result = (await resp.json()) as {
    predictions?: Array<{ bytesBase64Encoded: string; mimeType: string }>;
  };

  const data = (result.predictions ?? []).map((p) => ({
    b64_json: p.bytesBase64Encoded,
    revised_prompt: body.prompt,
  }));

  return Response.json({
    created: Math.floor(Date.now() / 1000),
    data,
  });
}

// ---- Veo: 视频生成 ----

interface VideoGenerationRequest {
  model?: string;
  prompt: string;
  duration?: number;
  aspect_ratio?: string;
  resolution?: string;
  generate_audio?: boolean;
  image?: string; // base64 or URL for image-to-video
}

function getVeoUrl(credentials: ServiceAccountKey, model: string, region: string): string {
  const loc = mediaRegion(region);
  return `https://${loc}-aiplatform.googleapis.com/v1/projects/${credentials.project_id}/locations/${loc}/publishers/google/models/${model}:predictLongRunning`;
}

function getOperationUrl(operationName: string, region: string): string {
  const loc = region === "global" ? "us-central1" : region;
  return `https://${loc}-aiplatform.googleapis.com/v1/${operationName}`;
}

export async function handleVideoGeneration(
  req: Request,
  credentials: ServiceAccountKey,
  region: string,
): Promise<Response> {
  const body = (await req.json()) as VideoGenerationRequest;
  const model = body.model || "veo-3.0-generate-001";

  console.log(`[video] model=${model} prompt="${body.prompt.slice(0, 60)}..." duration=${body.duration ?? 8}s`);

  const instance: Record<string, unknown> = { prompt: body.prompt };

  // image-to-video
  if (body.image) {
    if (body.image.startsWith("data:")) {
      const match = body.image.match(/^data:([^;]+);base64,(.+)$/);
      if (match) {
        instance.image = { bytesBase64Encoded: match[2], mimeType: match[1] };
      }
    } else if (body.image.startsWith("http")) {
      const imgResp = await fetch(body.image);
      const buf = await imgResp.arrayBuffer();
      const mimeType = imgResp.headers.get("content-type")?.split(";")[0] || "image/png";
      instance.image = { bytesBase64Encoded: Buffer.from(buf).toString("base64"), mimeType };
    }
  }

  const veoBody = {
    instances: [instance],
    parameters: {
      aspectRatio: body.aspect_ratio || "16:9",
      durationSeconds: body.duration ?? 8,
      generateAudio: body.generate_audio ?? true,
      sampleCount: 1,
      ...(body.resolution ? { resolution: body.resolution } : {}),
    },
  };

  const accessToken = await getAccessToken(credentials);
  const url = getVeoUrl(credentials, model, region);

  const resp = await fetch(url, {
    method: "POST",
    headers: {
      Authorization: `Bearer ${accessToken}`,
      "Content-Type": "application/json",
      "x-goog-user-project": credentials.project_id,
    },
    body: JSON.stringify(veoBody),
  });

  if (!resp.ok) {
    const text = await resp.text();
    return Response.json(
      { error: { message: `Veo: ${text}`, type: "api_error", code: resp.status } },
      { status: resp.status },
    );
  }

  const operation = (await resp.json()) as { name: string; done?: boolean; response?: unknown };

  // 轮询等待操作完成（最长 5 分钟）
  const maxWait = 300_000;
  const interval = 5_000;
  let elapsed = 0;

  while (!operation.done && elapsed < maxWait) {
    await new Promise((r) => setTimeout(r, interval));
    elapsed += interval;

    const pollResp = await fetch(getOperationUrl(operation.name, region), {
      headers: {
        Authorization: `Bearer ${await getAccessToken(credentials)}`,
        "x-goog-user-project": credentials.project_id,
      },
    });

    if (!pollResp.ok) continue;

    const pollResult = (await pollResp.json()) as {
      name: string;
      done?: boolean;
      response?: { generateVideoResponse?: { generatedSamples?: Array<{ video?: { uri?: string; bytesBase64Encoded?: string }; audio?: unknown }> } };
      error?: { message: string };
    };

    if (pollResult.error) {
      return Response.json(
        { error: { message: `Veo: ${pollResult.error.message}`, type: "api_error" } },
        { status: 500 },
      );
    }

    if (pollResult.done) {
      const samples = pollResult.response?.generateVideoResponse?.generatedSamples ?? [];
      return Response.json({
        created: Math.floor(Date.now() / 1000),
        model,
        data: samples.map((s) => ({
          b64_video: s.video?.bytesBase64Encoded,
          uri: s.video?.uri,
        })),
      });
    }

    console.log(`[video] polling... ${elapsed / 1000}s`);
  }

  return Response.json({
    created: Math.floor(Date.now() / 1000),
    model,
    status: "processing",
    operation_name: operation.name,
    message: "Video generation still in progress. Use operation_name to check status.",
  });
}

// ---- 检查视频操作状态 ----

export async function handleVideoStatus(
  req: Request,
  credentials: ServiceAccountKey,
  region: string,
): Promise<Response> {
  const { operation_name } = (await req.json()) as { operation_name: string };
  if (!operation_name) {
    return Response.json({ error: { message: "operation_name is required" } }, { status: 400 });
  }

  const accessToken = await getAccessToken(credentials);
  const resp = await fetch(getOperationUrl(operation_name, region), {
    headers: {
      Authorization: `Bearer ${accessToken}`,
      "x-goog-user-project": credentials.project_id,
    },
  });

  if (!resp.ok) {
    const text = await resp.text();
    return Response.json({ error: { message: text } }, { status: resp.status });
  }

  return Response.json(await resp.json());
}
