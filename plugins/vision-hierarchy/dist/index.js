// @bun
// src/index.ts
import path2 from "path";
import { fileURLToPath } from "url";
import { tool } from "@opencode-ai/plugin";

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
function pngAttachment(base64, filename) {
  return {
    type: "file",
    mime: "image/png",
    url: `data:image/png;base64,${base64}`,
    filename
  };
}
var VisionHierarchyPlugin = async () => {
  const client = new SidecarClient(resolveSidecarDir());
  return {
    tool: {
      vision_inspect: tool({
        description: "Analyze an image with a local hierarchical vision encoder (DINOv3/DINOv2 + GroundingDINO + optional Depth Anything V2). Returns a Set-of-Mark overlay PNG, auto-crops of query-matched or dense regions, and a structured region/occlusion table.",
        args: {
          path: tool.schema.string().describe("Path to the image file"),
          query: tool.schema.string().optional().describe("Optional text query or comma-separated objects to spotlight and crop"),
          granularity: tool.schema.enum(["coarse", "medium", "fine"]).optional().describe("Initial grouping granularity (default: medium)"),
          include_depth: tool.schema.boolean().optional().describe("Estimate relative 3D depth per group (0=nearest, 1=farthest)"),
          max_crops: tool.schema.number().int().min(0).max(4).optional().describe("Maximum number of native high-res crops to attach (default: 2)")
        },
        async execute(args, context) {
          const absPath = resolveImagePath(args.path, context.directory);
          const res = await client.call("inspect", {
            path: absPath,
            query: args.query,
            granularity: args.granularity ?? "medium",
            include_depth: args.include_depth ?? false,
            max_crops: args.max_crops ?? 2
          });
          const attachments = [
            pngAttachment(res.overlay_b64, "overlay.png"),
            ...res.crops.map((c) => pngAttachment(c.data_b64, c.filename))
          ];
          const cropNotes = res.crops.map((c) => ({
            filename: c.filename,
            reason: c.reason,
            bbox_norm: c.bbox_norm
          }));
          return {
            title: `Vision inspect: ${path2.basename(absPath)}`,
            output: JSON.stringify({ ...res.summary, attached_crops: cropNotes }, null, 2),
            attachments
          };
        }
      }),
      vision_regroup: tool({
        description: "Re-cut a previously inspected image's cached merge tree at a coarser or finer granularity on CPU (zero GPU rerun). Returns an updated Set-of-Mark overlay and region table.",
        args: {
          path: tool.schema.string().describe("Path to the previously inspected image"),
          granularity: tool.schema.enum(["coarse", "medium", "fine"]).optional().describe("Target preset granularity (default: fine)"),
          tau: tool.schema.number().min(0.05).max(0.95).optional().describe("Optional explicit cosine affinity threshold in (0.05, 0.95)")
        },
        async execute(args, context) {
          const absPath = resolveImagePath(args.path, context.directory);
          const res = await client.call("regroup", {
            path: absPath,
            granularity: args.granularity ?? "fine",
            tau: args.tau
          });
          return {
            title: `Vision regroup (${args.tau ?? args.granularity ?? "fine"}): ${path2.basename(absPath)}`,
            output: JSON.stringify(res.summary, null, 2),
            attachments: [pngAttachment(res.overlay_b64, "overlay_regrouped.png")]
          };
        }
      }),
      vision_crop: tool({
        description: "Slice a native full-resolution crop of a specific group or component ID (for example G4 or G4a) from the original image.",
        args: {
          path: tool.schema.string().describe("Path to the image file"),
          group_id: tool.schema.string().describe("Group or split-component ID from vision_inspect (e.g. G3, G4a)")
        },
        async execute(args, context) {
          const absPath = resolveImagePath(args.path, context.directory);
          const res = await client.call("crop", {
            path: absPath,
            group_id: args.group_id
          });
          return {
            title: `Vision crop ${res.id}: ${path2.basename(absPath)}`,
            output: JSON.stringify({ id: res.id, bbox_norm: res.bbox_norm, filename: res.filename }, null, 2),
            attachments: [pngAttachment(res.data_b64, res.filename)]
          };
        }
      }),
      vision_match_views: tool({
        description: "Match semantic groups across 2 or more camera views of the same 3D space or object. Returns color-matched overlays with consistent Obj-K IDs and a cross-view visibility table.",
        args: {
          paths: tool.schema.array(tool.schema.string()).min(2).max(6).describe("Ordered list of 2 to 6 camera view image paths"),
          granularity: tool.schema.enum(["coarse", "medium", "fine"]).optional().describe("Grouping granularity per view (default: medium)"),
          similarity_threshold: tool.schema.number().min(0.4).max(0.95).optional().describe("Minimum cosine similarity to link objects across views (default: 0.68)")
        },
        async execute(args, context) {
          const absPaths = args.paths.map((p) => resolveImagePath(p, context.directory));
          const res = await client.call("match_views", {
            paths: absPaths,
            granularity: args.granularity ?? "medium",
            similarity_threshold: args.similarity_threshold ?? 0.68
          });
          return {
            title: `Vision match views (${absPaths.length} frames)`,
            output: JSON.stringify(res.summary, null, 2),
            attachments: res.overlays.map((o) => pngAttachment(o.data_b64, o.filename))
          };
        }
      })
    },
    async dispose() {
      await client.dispose();
    }
  };
};
var src_default = VisionHierarchyPlugin;
export {
  src_default as default,
  VisionHierarchyPlugin
};
