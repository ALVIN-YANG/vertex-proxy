// API Key 认证 + IP 速率限制

const API_KEYS = new Set(
  (process.env.API_KEYS || "")
    .split(",")
    .map((k) => k.trim())
    .filter(Boolean),
);

const RATE_LIMIT = Number(process.env.RATE_LIMIT) || 60; // 每分钟请求数
const RATE_WINDOW = 60_000;

interface RateBucket {
  count: number;
  resetAt: number;
}

const ipBuckets = new Map<string, RateBucket>();

// ---- 统计数据（供管理面板使用） ----

export interface Stats {
  startedAt: number;
  totalRequests: number;
  totalBlocked: number;
  byModel: Record<string, number>;
  recentErrors: Array<{ time: number; path: string; status: number; message: string }>;
}

export const stats: Stats = {
  startedAt: Date.now(),
  totalRequests: 0,
  totalBlocked: 0,
  byModel: {},
  recentErrors: [],
};

export function recordRequest(model?: string) {
  stats.totalRequests++;
  if (model) {
    stats.byModel[model] = (stats.byModel[model] || 0) + 1;
  }
}

export function recordError(path: string, status: number, message: string) {
  stats.recentErrors.push({ time: Date.now(), path, status, message });
  if (stats.recentErrors.length > 50) stats.recentErrors.shift();
}

// ---- 认证检查 ----

export function checkAuth(req: Request): Response | null {
  if (API_KEYS.size === 0) return null; // 未配置则跳过

  const authHeader = req.headers.get("Authorization") || "";
  const token = authHeader.startsWith("Bearer ") ? authHeader.slice(7).trim() : "";

  if (!token || !API_KEYS.has(token)) {
    stats.totalBlocked++;
    return Response.json(
      { error: { message: "Invalid or missing API key", type: "auth_error", code: 401 } },
      { status: 401 },
    );
  }
  return null;
}

// ---- 速率限制 ----

function getClientIp(req: Request): string {
  return (
    req.headers.get("x-forwarded-for")?.split(",")[0]?.trim() ||
    req.headers.get("x-real-ip") ||
    "unknown"
  );
}

export function checkRateLimit(req: Request): Response | null {
  if (RATE_LIMIT <= 0) return null;

  const ip = getClientIp(req);
  const now = Date.now();
  let bucket = ipBuckets.get(ip);

  if (!bucket || now >= bucket.resetAt) {
    bucket = { count: 0, resetAt: now + RATE_WINDOW };
    ipBuckets.set(ip, bucket);
  }

  bucket.count++;

  if (bucket.count > RATE_LIMIT) {
    stats.totalBlocked++;
    return Response.json(
      {
        error: {
          message: `Rate limit exceeded (${RATE_LIMIT} req/min). Retry after ${Math.ceil((bucket.resetAt - now) / 1000)}s.`,
          type: "rate_limit_error",
          code: 429,
        },
      },
      { status: 429, headers: { "Retry-After": String(Math.ceil((bucket.resetAt - now) / 1000)) } },
    );
  }
  return null;
}

// 定期清理过期桶
setInterval(() => {
  const now = Date.now();
  for (const [ip, bucket] of ipBuckets) {
    if (now >= bucket.resetAt) ipBuckets.delete(ip);
  }
}, RATE_WINDOW);
