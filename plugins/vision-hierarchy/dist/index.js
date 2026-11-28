// @bun
// src/index.ts
import path2 from "path";
import { fileURLToPath } from "url";
import { Plugin } from "@opencode/plugin";

// src/sidecar-client.ts
import { spawn } from "child_process";
import fs from "fs";
import os from "os";
import path from "path";
import readline from "readline";
function resolveUvBin() {
  if (process.env.VISION_UV_BIN) {
    return process.env.VISION_UV_BIN;
  }
  const candidates = [
    path.join(os.homedir(), ".local", "bin", "uv"),
    path.join(os.homedir(), ".cargo", "bin", "uv"),
    "/opt/homebrew/bin/uv",
    "/usr/local/bin/uv"
  ];
  for (const candidate of candidates) {
    if (fs.existsSync(candidate)) {
      return candidate;
    }
  }
  return "uv";
}

class SidecarClient {
  sidecarDir;
  proc = null;
  nextId = 1;
  pending = new Map;
  constructor(sidecarDir) {
    this.sidecarDir = sidecarDir;
  }
  ensureStarted() {
    if (this.proc && !this.proc.killed && this.proc.exitCode === null) {
      return this.proc;
    }
    const uvBin = resolveUvBin();
    const child = spawn(uvBin, ["run", "--directory", this.sidecarDir, "python", "-m", "vision_sidecar.server"], {
      stdio: ["pipe", "pipe", "pipe"],
      env: { ...process.env }
    });
    child.stderr.resume();
    const rl = readline.createInterface({ input: child.stdout });
    rl.on("line", (line) => {
      const trimmed = line.trim();
      if (!trimmed)
        return;
      try {
        const msg = JSON.parse(trimmed);
        const entry = this.pending.get(msg.id);
        if (!entry)
          return;
        clearTimeout(entry.timer);
        this.pending.delete(msg.id);
        if (msg.ok) {
          entry.resolve(msg.result);
        } else {
          entry.reject(new Error(msg.error || "Sidecar returned an error"));
        }
      } catch (err) {}
    });
    child.on("exit", (code, signal) => {
      const err = new Error(`Vision sidecar exited unexpectedly (code=${code}, signal=${signal})`);
      for (const [id, entry] of this.pending.entries()) {
        clearTimeout(entry.timer);
        entry.reject(err);
        this.pending.delete(id);
      }
      if (this.proc === child) {
        this.proc = null;
      }
    });
    this.proc = child;
    return child;
  }
  warmup() {
    try {
      this.ensureStarted();
    } catch {}
  }
  async call(method, params = {}, timeoutMs = 120000) {
    const child = this.ensureStarted();
    const id = this.nextId++;
    return new Promise((resolve, reject) => {
      const timer = setTimeout(() => {
        this.pending.delete(id);
        reject(new Error(`Vision sidecar timed out on '${method}' after ${timeoutMs}ms`));
      }, timeoutMs);
      this.pending.set(id, {
        resolve: (v) => resolve(v),
        reject,
        timer
      });
      const payload = JSON.stringify({ id, method, params }) + `
`;
      child.stdin.write(payload, (err) => {
        if (err) {
          clearTimeout(timer);
          this.pending.delete(id);
          reject(err);
        }
      });
    });
  }
  async dispose() {
    const child = this.proc;
    this.proc = null;
    if (!child || child.killed)
      return;
    child.stdin.end();
    child.kill("SIGTERM");
  }
}

// src/index.ts
function resolveSidecarDir() {
  if (process.env.VISION_SIDECAR_DIR) {
    return path2.resolve(process.env.VISION_SIDECAR_DIR);
  }
  const here = path2.dirname(fileURLToPath(import.meta.url));
  return path2.resolve(here, "../sidecar");
}
function resolveImagePath(inputPath, directory) {
  return path2.isAbsolute(inputPath) ? inputPath : path2.resolve(directory, inputPath);
}
function jpegContent(base64, name) {
  return {
    type: "file",
    uri: `data:image/jpeg;base64,${base64}`,
    mime: "image/jpeg",
    name
  };
}
var openVisionPlugin = Plugin.define({
  id: "open-vision",
  async setup(context) {
    const client = new SidecarClient(resolveSidecarDir());
    client.warmup();
    const workDir = String(context.location.directory);
    const registration = await context.tool.transform((tools) => {
      tools.add({
        name: "vision_inspect",
        description: "Analyze an image with a local hierarchical vision encoder (DINOv2/DINOv3 + GroundingDINO + optional Depth Anything V2). Returns a Set-of-Mark overlay, auto-crops, and a structured region/occlusion table. If you can already see the image or know candidate objects, pass them in 'query' on the first call so labels and crops are bound in one pass instead of calling vision_inspect twice.",
        input: {
          type: "object",
          properties: {
            path: { type: "string", description: "Path to the image file" },
            query: {
              type: "string",
              description: "Comma-separated objects to label, spotlight, and crop via GroundingDINO. Pass this on the first call whenever you already know candidate objects."
            },
            granularity: {
              type: "string",
              enum: ["coarse", "medium", "fine"],
              description: "Initial grouping granularity (default: medium)"
            },
            include_depth: {
              type: "boolean",
              description: "Estimate relative 3D depth per group (0=nearest, 1=farthest)"
            },
            max_crops: {
              type: "integer",
              minimum: 0,
              maximum: 4,
              description: "Maximum number of native high-res crops to attach (default: 2)"
            }
          },
          required: ["path"]
        },
        async execute(raw) {
          const args = raw;
          const absPath = resolveImagePath(args.path, workDir);
          const res = await client.call("inspect", {
            path: absPath,
            query: args.query,
            granularity: args.granularity ?? "medium",
            include_depth: args.include_depth ?? false,
            max_crops: args.max_crops ?? 2
          });
          const cropNotes = res.crops.map((c) => ({
            filename: c.filename,
            reason: c.reason,
            bbox_norm: c.bbox_norm
          }));
          return {
            content: [
              {
                type: "text",
                text: JSON.stringify({ ...res.summary, attached_crops: cropNotes }, null, 2)
              },
              jpegContent(res.overlay_b64, "overlay.jpg"),
              ...res.crops.map((c) => jpegContent(c.data_b64, c.filename))
            ],
            metadata: { title: `Vision inspect: ${path2.basename(absPath)}` }
          };
        }
      });
      tools.add({
        name: "vision_regroup",
        description: "Re-cut a previously inspected image's cached merge tree at a coarser or finer granularity on CPU (zero GPU rerun). Returns an updated Set-of-Mark overlay and region table.",
        input: {
          type: "object",
          properties: {
            path: { type: "string", description: "Path to the previously inspected image" },
            granularity: {
              type: "string",
              enum: ["coarse", "medium", "fine"],
              description: "Target preset granularity (default: fine)"
            },
            tau: {
              type: "number",
              minimum: 0.05,
              maximum: 0.95,
              description: "Optional explicit cosine affinity threshold in (0.05, 0.95)"
            }
          },
          required: ["path"]
        },
        async execute(raw) {
          const args = raw;
          const absPath = resolveImagePath(args.path, workDir);
          const res = await client.call("regroup", {
            path: absPath,
            granularity: args.granularity ?? "fine",
            tau: args.tau
          });
          return {
            content: [
              { type: "text", text: JSON.stringify(res.summary, null, 2) },
              jpegContent(res.overlay_b64, "overlay_regrouped.jpg")
            ],
            metadata: {
              title: `Vision regroup (${args.tau ?? args.granularity ?? "fine"}): ${path2.basename(absPath)}`
            }
          };
        }
      });
      tools.add({
        name: "vision_crop",
        description: "Slice a native full-resolution crop of a specific group or component ID (for example G4 or G4a) from the original image.",
        input: {
          type: "object",
          properties: {
            path: { type: "string", description: "Path to the image file" },
            group_id: {
              type: "string",
              description: "Group or split-component ID from vision_inspect (e.g. G3, G4a)"
            }
          },
          required: ["path", "group_id"]
        },
        async execute(raw) {
          const args = raw;
          const absPath = resolveImagePath(args.path, workDir);
          const res = await client.call("crop", {
            path: absPath,
            group_id: args.group_id
          });
          return {
            content: [
              {
                type: "text",
                text: JSON.stringify({ id: res.id, bbox_norm: res.bbox_norm, filename: res.filename }, null, 2)
              },
              jpegContent(res.data_b64, res.filename)
            ],
            metadata: { title: `Vision crop ${res.id}: ${path2.basename(absPath)}` }
          };
        }
      });
      tools.add({
        name: "vision_match_views",
        description: "Match semantic groups across 2 or more camera views of the same 3D space or object. Returns color-matched overlays with consistent Obj-K IDs and a cross-view visibility table.",
        input: {
          type: "object",
          properties: {
            paths: {
              type: "array",
              items: { type: "string" },
              minItems: 2,
              maxItems: 6,
              description: "Ordered list of 2 to 6 camera view image paths"
            },
            granularity: {
              type: "string",
              enum: ["coarse", "medium", "fine"],
              description: "Grouping granularity per view (default: medium)"
            },
            similarity_threshold: {
              type: "number",
              minimum: 0.4,
              maximum: 0.95,
              description: "Minimum cosine similarity to link objects across views (default: 0.68)"
            }
          },
          required: ["paths"]
        },
        async execute(raw) {
          const args = raw;
          const absPaths = args.paths.map((p) => resolveImagePath(p, workDir));
          const res = await client.call("match_views", {
            paths: absPaths,
            granularity: args.granularity ?? "medium",
            similarity_threshold: args.similarity_threshold ?? 0.68
          });
          return {
            content: [
              { type: "text", text: JSON.stringify(res.summary, null, 2) },
              ...res.overlays.map((o) => jpegContent(o.data_b64, o.filename))
            ],
            metadata: { title: `Vision match views (${absPaths.length} frames)` }
          };
        }
      });
    });
    return async () => {
      await registration.dispose();
      await client.dispose();
    };
  }
});
var src_default = openVisionPlugin;
export {
  src_default as default
};
