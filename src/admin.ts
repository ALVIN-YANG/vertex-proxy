import { stats, type Stats } from "./guard";

const ADMIN_PASSWORD = process.env.ADMIN_PASSWORD || "";

function formatUptime(ms: number): string {
  const s = Math.floor(ms / 1000);
  const d = Math.floor(s / 86400);
  const h = Math.floor((s % 86400) / 3600);
  const m = Math.floor((s % 3600) / 60);
  if (d > 0) return `${d}d ${h}h ${m}m`;
  if (h > 0) return `${h}h ${m}m`;
  return `${m}m`;
}

export function handleAdminPage(req: Request, config: { region: string; port: number; project: string; email: string; apiKeysCount: number; rateLimit: number }): Response {
  if (ADMIN_PASSWORD) {
    const url = new URL(req.url);
    if (url.searchParams.get("pwd") !== ADMIN_PASSWORD) {
      return new Response("Unauthorized – append ?pwd=YOUR_ADMIN_PASSWORD", { status: 401 });
    }
  }

  return new Response(renderHTML(config), {
    headers: { "Content-Type": "text/html; charset=utf-8" },
  });
}

export function handleStatsAPI(req: Request): Response {
  if (ADMIN_PASSWORD) {
    const url = new URL(req.url);
    if (url.searchParams.get("pwd") !== ADMIN_PASSWORD) {
      return Response.json({ error: "Unauthorized" }, { status: 401 });
    }
  }

  return Response.json({
    ...stats,
    uptime: Date.now() - stats.startedAt,
  });
}

function renderHTML(config: { region: string; port: number; project: string; email: string; apiKeysCount: number; rateLimit: number }): string {
  const uptime = formatUptime(Date.now() - stats.startedAt);
  const topModels = Object.entries(stats.byModel)
    .sort(([, a], [, b]) => b - a)
    .slice(0, 10);

  const pwd = ADMIN_PASSWORD ? `?pwd=${ADMIN_PASSWORD}` : "";

  return `<!DOCTYPE html>
<html lang="zh-CN">
<head>
<meta charset="utf-8">
<meta name="viewport" content="width=device-width, initial-scale=1">
<title>Vertex Proxy</title>
<style>
  * { margin: 0; padding: 0; box-sizing: border-box; }
  body { font-family: -apple-system, BlinkMacSystemFont, 'Segoe UI', system-ui, sans-serif; background: #0f1117; color: #e4e4e7; min-height: 100vh; }
  .container { max-width: 860px; margin: 0 auto; padding: 32px 20px; }
  h1 { font-size: 24px; font-weight: 600; margin-bottom: 4px; color: #fff; }
  .subtitle { color: #71717a; font-size: 14px; margin-bottom: 28px; }
  .grid { display: grid; grid-template-columns: repeat(auto-fit, minmax(180px, 1fr)); gap: 12px; margin-bottom: 28px; }
  .card { background: #18181b; border: 1px solid #27272a; border-radius: 12px; padding: 16px 18px; }
  .card-label { font-size: 12px; color: #71717a; text-transform: uppercase; letter-spacing: 0.5px; margin-bottom: 6px; }
  .card-value { font-size: 22px; font-weight: 600; color: #fff; }
  .card-value.green { color: #22c55e; }
  .card-value.red { color: #ef4444; }
  .card-value.blue { color: #3b82f6; }
  .section { background: #18181b; border: 1px solid #27272a; border-radius: 12px; padding: 20px; margin-bottom: 16px; }
  .section h2 { font-size: 15px; font-weight: 600; margin-bottom: 14px; color: #a1a1aa; }
  table { width: 100%; border-collapse: collapse; font-size: 13px; }
  th { text-align: left; color: #71717a; font-weight: 500; padding: 6px 8px; border-bottom: 1px solid #27272a; }
  td { padding: 7px 8px; border-bottom: 1px solid #1e1e22; }
  .tag { display: inline-block; padding: 2px 8px; border-radius: 6px; font-size: 11px; font-weight: 500; }
  .tag-chat { background: #1e3a5f; color: #60a5fa; }
  .tag-image { background: #3b1f4e; color: #c084fc; }
  .tag-video { background: #1a3a2a; color: #4ade80; }
  .tag-on { background: #14532d; color: #22c55e; }
  .tag-off { background: #451a03; color: #f97316; }
  .mono { font-family: 'SF Mono', Monaco, Consolas, monospace; font-size: 12px; color: #a1a1aa; }
  .bar { background: #27272a; border-radius: 4px; height: 6px; margin-top: 4px; position: relative; overflow: hidden; }
  .bar-fill { height: 100%; border-radius: 4px; background: #3b82f6; }
  .endpoint { padding: 8px 0; border-bottom: 1px solid #1e1e22; display: flex; align-items: center; gap: 8px; }
  .endpoint:last-child { border: none; }
  .method { font-size: 11px; font-weight: 700; padding: 2px 6px; border-radius: 4px; }
  .method-get { background: #14532d; color: #4ade80; }
  .method-post { background: #1e3a5f; color: #60a5fa; }
  .endpoint-path { font-family: 'SF Mono', Monaco, Consolas, monospace; font-size: 13px; }
  .footer { text-align: center; color: #3f3f46; font-size: 12px; margin-top: 32px; }
  @media (max-width: 600px) { .grid { grid-template-columns: 1fr 1fr; } }
</style>
</head>
<body>
<div class="container">
  <h1>⚡ Vertex Proxy</h1>
  <p class="subtitle">Vertex AI → OpenAI API 兼容代理</p>

  <div class="grid">
    <div class="card">
      <div class="card-label">运行时间</div>
      <div class="card-value">${uptime}</div>
    </div>
    <div class="card">
      <div class="card-label">总请求</div>
      <div class="card-value blue" id="total">${stats.totalRequests}</div>
    </div>
    <div class="card">
      <div class="card-label">已拦截</div>
      <div class="card-value red" id="blocked">${stats.totalBlocked}</div>
    </div>
    <div class="card">
      <div class="card-label">认证</div>
      <div class="card-value">${config.apiKeysCount > 0 ? `<span class="tag tag-on">ON</span> ${config.apiKeysCount} key` : '<span class="tag tag-off">OFF</span>'}</div>
    </div>
  </div>

  <div class="section">
    <h2>配置</h2>
    <table>
      <tr><td style="width:120px;color:#71717a">区域</td><td>${config.region}</td></tr>
      <tr><td style="color:#71717a">项目</td><td class="mono">${config.project}</td></tr>
      <tr><td style="color:#71717a">服务账号</td><td class="mono">${config.email}</td></tr>
      <tr><td style="color:#71717a">端口</td><td>${config.port}</td></tr>
      <tr><td style="color:#71717a">速率限制</td><td>${config.rateLimit > 0 ? config.rateLimit + " req/min per IP" : "无限制"}</td></tr>
    </table>
  </div>

  <div class="section">
    <h2>API 端点</h2>
    <div class="endpoint"><span class="method method-post">POST</span><span class="endpoint-path">/v1/chat/completions</span></div>
    <div class="endpoint"><span class="method method-post">POST</span><span class="endpoint-path">/v1/images/generations</span></div>
    <div class="endpoint"><span class="method method-post">POST</span><span class="endpoint-path">/v1/videos/generations</span></div>
    <div class="endpoint"><span class="method method-post">POST</span><span class="endpoint-path">/v1/videos/status</span></div>
    <div class="endpoint"><span class="method method-get">GET</span><span class="endpoint-path">/v1/models</span></div>
  </div>

  <div class="section">
    <h2>模型用量 Top 10</h2>
    <table id="model-table">
      <thead><tr><th>模型</th><th style="text-align:right">请求数</th><th style="width:30%"></th></tr></thead>
      <tbody>
        ${topModels.length === 0 ? '<tr><td colspan="3" style="color:#3f3f46">暂无数据</td></tr>' : topModels.map(([model, count]) => {
          const max = topModels[0][1];
          const pct = Math.round((count / max) * 100);
          const type = model.startsWith("imagen-") ? "image" : model.startsWith("veo-") ? "video" : "chat";
          return `<tr>
            <td><span class="tag tag-${type}">${type}</span> ${model}</td>
            <td style="text-align:right;font-weight:600">${count}</td>
            <td><div class="bar"><div class="bar-fill" style="width:${pct}%"></div></div></td>
          </tr>`;
        }).join("")}
      </tbody>
    </table>
  </div>

  ${stats.recentErrors.length > 0 ? `
  <div class="section">
    <h2>最近错误</h2>
    <table>
      <thead><tr><th>时间</th><th>路径</th><th>状态</th><th>消息</th></tr></thead>
      <tbody>
        ${stats.recentErrors.slice(-10).reverse().map(e => `
          <tr>
            <td class="mono">${new Date(e.time).toLocaleTimeString("zh-CN")}</td>
            <td class="mono">${e.path}</td>
            <td><span class="tag tag-off">${e.status}</span></td>
            <td style="max-width:300px;overflow:hidden;text-overflow:ellipsis;white-space:nowrap">${escapeHtml(e.message.slice(0, 120))}</td>
          </tr>
        `).join("")}
      </tbody>
    </table>
  </div>
  ` : ""}

  <p class="footer">Vertex Proxy · Bun ${typeof Bun !== "undefined" ? Bun.version : "?"}</p>
</div>

<script>
setInterval(async () => {
  try {
    const r = await fetch('/api/stats${pwd}');
    if (!r.ok) return;
    const d = await r.json();
    document.getElementById('total').textContent = d.totalRequests;
    document.getElementById('blocked').textContent = d.totalBlocked;
  } catch {}
}, 5000);
</script>
</body>
</html>`;
}

function escapeHtml(s: string): string {
  return s.replace(/&/g, "&amp;").replace(/</g, "&lt;").replace(/>/g, "&gt;").replace(/"/g, "&quot;");
}
