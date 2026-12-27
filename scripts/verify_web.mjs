#!/usr/bin/env node
// Zero-dependency headless Chrome verifier (Node >= 22):
//   node scripts/verify_web.mjs wgsl <wgsl-dir>
//   node scripts/verify_web.mjs smoke <wasm-dist-dir> <webgpu|webgl2>

import { spawn } from "node:child_process";
import fs from "node:fs";
import http from "node:http";
import os from "node:os";
import path from "node:path";

const MIME = {
  ".html": "text/html; charset=utf-8",
  ".js": "application/javascript; charset=utf-8",
  ".mjs": "application/javascript; charset=utf-8",
  ".wasm": "application/wasm",
  ".css": "text/css; charset=utf-8",
};

const NEGATIVE_WGSL = `@fragment fn fs(@location(0) x: f32) -> @location(0) vec4<f32> {
  var v = 0.0; if (x > 0.5) { v = dpdx(x); } return vec4<f32>(v, 0.0, 0.0, 1.0);
}`;

const ERROR_RE =
  /Invalid (ShaderModule|RenderPipeline|CommandBuffer)|WebGL.*INVALID_|panicked at|WASM_INIT_ERROR|unreachable executed/i;

function findChrome() {
  const names = [
    process.env.CHROME_BIN,
    "google-chrome",
    "google-chrome-stable",
    "chromium",
    "chromium-browser",
    "chrome",
  ].filter(Boolean);
  const dirs = (process.env.PATH || "").split(path.delimiter).filter(Boolean);
  for (const name of names) {
    if (name.includes(path.sep) || name.includes("/")) {
      if (fs.existsSync(name)) return name;
      continue;
    }
    for (const dir of dirs) {
      const full = path.join(dir, name);
      if (fs.existsSync(full)) return full;
    }
  }
  throw new Error("Chrome/Chromium not found on PATH. Install it or set CHROME_BIN.");
}

async function withServer(handler, fn) {
  const server = http.createServer(handler);
  await new Promise((r) => server.listen(0, "127.0.0.1", r));
  try {
    return await fn(`http://127.0.0.1:${server.address().port}/`);
  } finally {
    server.close();
  }
}

async function withChrome(extraArgs, fn) {
  const userDataDir = fs.mkdtempSync(path.join(os.tmpdir(), "gradmesh-chrome-"));
  const child = spawn(
    findChrome(),
    [
      "--headless=new",
      "--remote-debugging-port=0",
      `--user-data-dir=${userDataDir}`,
      "--no-first-run",
      "--no-default-browser-check",
      "--mute-audio",
      ...extraArgs,
      "about:blank",
    ],
    { stdio: ["ignore", "pipe", "pipe"] },
  );

  let ws;
  try {
    const wsUrl = await new Promise((resolve, reject) => {
      let stderr = "";
      const timer = setTimeout(() => reject(new Error(`Chrome DevTools timeout\n${stderr}`)), 20000);
      const onData = (chunk) => {
        stderr += chunk.toString("utf8");
        const m = stderr.match(/DevTools listening on (ws:\/\/\S+)/);
        if (m) {
          clearTimeout(timer);
          child.stderr.off("data", onData);
          resolve(m[1]);
        }
      };
      child.stderr.on("data", onData);
      child.once("exit", (code, sig) => {
        clearTimeout(timer);
        reject(new Error(`Chrome exited early (code=${code}, signal=${sig})\n${stderr}`));
      });
    });

    ws = new WebSocket(wsUrl);
    await new Promise((res, rej) => {
      ws.addEventListener("open", res, { once: true });
      ws.addEventListener("error", (e) => rej(new Error(`WS error: ${e.message || e}`)), { once: true });
    });

    let nextId = 1;
    const pending = new Map();
    const listeners = new Map();
    ws.addEventListener("message", (ev) => {
      const msg = JSON.parse(String(ev.data));
      if (msg.id !== undefined) {
        const p = pending.get(msg.id);
        if (!p) return;
        pending.delete(msg.id);
        msg.error ? p.reject(new Error(`CDP ${msg.error.message}`)) : p.resolve(msg.result);
      } else {
        for (const cb of listeners.get(msg.method) || []) cb(msg.params);
      }
    });
    const send = (method, params = {}, sessionId = undefined) =>
      new Promise((resolve, reject) => {
        const id = nextId++;
        pending.set(id, { resolve, reject });
        ws.send(JSON.stringify(sessionId ? { id, method, params, sessionId } : { id, method, params }));
      });
    const on = (method, cb) => {
      if (!listeners.has(method)) listeners.set(method, []);
      listeners.get(method).push(cb);
    };

    const { targetId } = await send("Target.createTarget", { url: "about:blank" });
    const { sessionId } = await send("Target.attachToTarget", { targetId, flatten: true });
    return await fn({ send, on, sessionId });
  } finally {
    try { ws?.close(); } catch {}
    if (!child.killed) {
      child.kill("SIGTERM");
      await new Promise((r) => {
        const t = setTimeout(() => { if (!child.killed) child.kill("SIGKILL"); r(); }, 3000);
        child.once("exit", () => { clearTimeout(t); r(); });
      });
    }
    try { fs.rmSync(userDataDir, { recursive: true, force: true, maxRetries: 5, retryDelay: 100 }); } catch {}
  }
}

async function runWgsl(dir) {
  const files = fs.readdirSync(dir).filter((f) => f.endsWith(".wgsl")).sort();
  if (!files.length) throw new Error(`No .wgsl files in ${dir}`);
  const shaders = files.map((name) => ({ name, code: fs.readFileSync(path.join(dir, name), "utf8") }));

  await withServer(
    (_req, res) => { res.writeHead(200, { "Content-Type": MIME[".html"] }); res.end("<!doctype html>"); },
    (url) =>
      withChrome(["--enable-unsafe-webgpu"], async ({ send, on, sessionId }) => {
        await send("Page.enable", {}, sessionId);
        await send("Runtime.enable", {}, sessionId);
        const loaded = new Promise((r) => on("Page.loadEventFired", r));
        await send("Page.navigate", { url }, sessionId);
        await loaded;

        const expr = `(async () => {
          const adapter = await navigator.gpu?.requestAdapter();
          if (!adapter) return { fatal: "WebGPU adapter unavailable" };
          const device = await adapter.requestDevice();
          const check = async (name, code) => {
            const info = await device.createShaderModule({ label: name, code }).getCompilationInfo();
            return { name, errors: info.messages.filter((m) => m.type === "error") };
          };
          const neg = await check("negative.wgsl", ${JSON.stringify(NEGATIVE_WGSL)});
          if (!neg.errors.length) return { fatal: "Dawn failed to reject non-uniform dpdx" };
          const results = [];
          for (const s of ${JSON.stringify(shaders)}) results.push(await check(s.name, s.code));
          return { negCount: neg.errors.length, results };
        })()`;
        const { result, exceptionDetails } = await send(
          "Runtime.evaluate",
          { expression: expr, awaitPromise: true, returnByValue: true },
          sessionId,
        );
        if (exceptionDetails) throw new Error(JSON.stringify(exceptionDetails));
        const out = result?.value;
        if (!out || out.fatal) throw new Error(out?.fatal || "Dawn check failed");

        console.log(`Dawn negative uniformity self-check: rejected (${out.negCount} error(s))`);
        let failed = 0;
        for (const r of out.results) {
          if (r.errors.length) {
            failed++;
            console.error(`FAIL ${r.name}:`, r.errors.map((e) => `L${e.lineNum}:${e.linePos} ${e.message}`).join("; "));
          } else {
            console.log(`PASS ${r.name}`);
          }
        }
        if (failed) process.exit(1);
        console.log(`All ${out.results.length} shaders passed Dawn/Tint WGSL validation.`);
      }),
  );
}

async function runSmoke(distDir, mode) {
  const root = path.resolve(distDir);
  const timeoutMs = Number(process.env.WEB_SMOKE_TIMEOUT_MS || 45000);
  const html = `<!doctype html><html><body style="margin:0;background:#000;overflow:hidden">
<script type="module">
import init from "./web_smoke.js";
init().catch((e) => { if (!String(e?.message || e).includes("Using exceptions for control flow")) console.error("WASM_INIT_ERROR:", e); });
</script></body></html>`;

  const handler = (req, res) => {
    const reqPath = (req.url || "/").split("?")[0];
    if (reqPath === "/favicon.ico") return res.writeHead(204).end();
    if (reqPath === "/" || reqPath === "/index.html") {
      return res.writeHead(200, { "Content-Type": MIME[".html"] }).end(html);
    }
    const full = path.join(root, path.normalize(reqPath).replace(/^(\.\.[/\\])+/, ""));
    if (!full.startsWith(root) || !fs.existsSync(full)) return res.writeHead(404).end();
    res.writeHead(200, { "Content-Type": MIME[path.extname(full)] || "application/octet-stream" });
    fs.createReadStream(full).pipe(res);
  };

  const args = [mode === "webgpu" ? "--enable-unsafe-webgpu" : "--disable-webgpu", "--window-size=640,360"];
  await withServer(handler, (url) =>
    withChrome(args, async ({ send, on, sessionId }) => {
      await send("Page.enable", {}, sessionId);
      await send("Runtime.enable", {}, sessionId);
      await send("Log.enable", {}, sessionId);
      await send("Emulation.setDeviceMetricsOverride", { width: 640, height: 360, deviceScaleFactor: 1, mobile: false }, sessionId);

      const errors = [];
      let readyResolve;
      const ready = new Promise((r) => { readyResolve = r; });
      const checkMsg = (src, text) => {
        if (text.includes("GRADMESH_WEB_SMOKE_READY")) readyResolve();
        if (src === "error" || ERROR_RE.test(text)) errors.push(`[${src}] ${text}`);
      };
      on("Runtime.consoleAPICalled", (p) => {
        const text = (p.args || []).map((a) => a.value ?? a.description ?? "").join(" ");
        checkMsg(p.type === "error" ? "error" : `console.${p.type}`, text);
      });
      on("Runtime.exceptionThrown", (p) => {
        const text = p.exceptionDetails?.exception?.description || p.exceptionDetails?.text || "exception";
        if (!text.includes("Using exceptions for control flow")) errors.push(`[pageerror] ${text}`);
      });
      on("Log.entryAdded", (p) => {
        const text = p.entry?.text || "";
        if (p.entry?.level === "error" || ERROR_RE.test(text)) errors.push(`[log] ${text}`);
      });

      await send("Page.navigate", { url }, sessionId);
      let tid;
      try {
        await Promise.race([
          ready,
          new Promise((_, rej) => {
            tid = setTimeout(() => rej(new Error(`[${mode}] Timeout (${timeoutMs}ms)\n${errors.join("\n")}`)), timeoutMs);
          }),
        ]);
      } finally {
        clearTimeout(tid);
      }

      await send("Runtime.evaluate", { expression: "new Promise(r => requestAnimationFrame(() => requestAnimationFrame(r)))", awaitPromise: true }, sessionId);
      const { data: png } = await send("Page.captureScreenshot", { format: "png" }, sessionId);
      const sample = `(async () => {
        const img = new Image(); img.src = "data:image/png;base64,${png}"; await img.decode();
        const c = Object.assign(document.createElement("canvas"), { width: img.width, height: img.height });
        const ctx = c.getContext("2d"); ctx.drawImage(img, 0, 0);
        const { data, width, height } = ctx.getImageData(0, 0, c.width, c.height);
        const colors = new Set(); let nonBlack = 0;
        for (let gy = 0; gy < 32; gy++) for (let gx = 0; gx < 32; gx++) {
          const i = (Math.floor((gy * height) / 32) * width + Math.floor((gx * width) / 32)) * 4;
          colors.add((data[i] << 16) | (data[i + 1] << 8) | data[i + 2]);
          if (data[i] + data[i + 1] + data[i + 2] > 12) nonBlack++;
        }
        return { width, height, distinctColors: colors.size, nonBlack };
      })()`;
      const stats = (await send("Runtime.evaluate", { expression: sample, awaitPromise: true, returnByValue: true }, sessionId)).result?.value;

      if (errors.length) { console.error(`[${mode}] Failed:\n${errors.join("\n")}`); process.exit(1); }
      if (!stats || stats.distinctColors <= 1 || !stats.nonBlack) {
        console.error(`[${mode}] Blank frame: ${JSON.stringify(stats)}`);
        process.exit(1);
      }
      console.log(`PASS [${mode}] ${stats.width}x${stats.height}, ${stats.distinctColors} colors, ${stats.nonBlack} non-black, 0 errors`);
    }),
  );
}

const [, , cmd, a, b] = process.argv;
if (cmd === "wgsl" && a && fs.existsSync(a)) {
  await runWgsl(a);
} else if (cmd === "smoke" && a && fs.existsSync(a) && ["webgpu", "webgl2"].includes(b)) {
  await runSmoke(a, b);
} else {
  console.error("Usage: verify_web.mjs <wgsl <dir> | smoke <dist-dir> <webgpu|webgl2>>");
  process.exit(2);
}
