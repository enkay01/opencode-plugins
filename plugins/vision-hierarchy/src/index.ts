import path from "node:path";
import { fileURLToPath } from "node:url";
import { Plugin } from "@opencode/plugin";
import { SidecarClient } from "./sidecar-client.js";

interface InspectResult {
  summary: Record<string, unknown>;
  overlay_b64: string;
  crops: Array<{
    filename: string;
    reason: string;
    bbox_norm: number[];
    data_b64: string;
  }>;
}

interface RegroupResult {
  summary: Record<string, unknown>;
  overlay_b64: string;
  gpu_rerun: boolean;
}

interface CropResult {
  id: string;
  filename: string;
  bbox_norm: number[];
  data_b64: string;
}

interface MatchViewsResult {
  summary: Record<string, unknown>;
  overlays: Array<{
    view: number;
    filename: string;
    data_b64: string;
  }>;
}

function resolveSidecarDir(): string {
  if (process.env.VISION_SIDECAR_DIR) {
    return path.resolve(process.env.VISION_SIDECAR_DIR);
  }
  const here = path.dirname(fileURLToPath(import.meta.url));
  return path.resolve(here, "../sidecar");
}

function resolveImagePath(inputPath: string, directory: string): string {
  return path.isAbsolute(inputPath)
    ? inputPath
    : path.resolve(directory, inputPath);
}

function jpegContent(base64: string, name: string) {
  return {
    type: "file" as const,
    uri: `data:image/jpeg;base64,${base64}`,
    mime: "image/jpeg",
    name,
  };
}

const openVisionPlugin = Plugin.define({
  id: "open-vision",
  async setup(context) {
    const client = new SidecarClient(resolveSidecarDir());
    client.warmup();
    const workDir = String(context.location.directory);

    const registration = await context.tool.transform((tools) => {
      tools.add({
        name: "vision_inspect",
        description:
          "Analyze an image with a local hierarchical vision encoder (DINOv2/DINOv3 + GroundingDINO + optional Depth Anything V2). Returns a Set-of-Mark overlay, auto-crops, and a structured region/occlusion table. If you can already see the image or know candidate objects, pass them in 'query' on the first call so labels and crops are bound in one pass instead of calling vision_inspect twice.",
        input: {
          type: "object",
          properties: {
            path: { type: "string", description: "Path to the image file" },
            query: {
              type: "string",
              description:
                "Comma-separated objects to label, spotlight, and crop via GroundingDINO. Pass this on the first call whenever you already know candidate objects.",
            },
            granularity: {
              type: "string",
              enum: ["coarse", "medium", "fine"],
              description: "Initial grouping granularity (default: medium)",
            },
            include_depth: {
              type: "boolean",
              description: "Estimate relative 3D depth per group (0=nearest, 1=farthest)",
            },
            max_crops: {
              type: "integer",
              minimum: 0,
              maximum: 4,
              description: "Maximum number of native high-res crops to attach (default: 2)",
            },
          },
          required: ["path"],
        },
        async execute(raw) {
          const args = raw as {
            path: string;
            query?: string;
            granularity?: "coarse" | "medium" | "fine";
            include_depth?: boolean;
            max_crops?: number;
          };
          const absPath = resolveImagePath(args.path, workDir);
          const res = await client.call<InspectResult>("inspect", {
            path: absPath,
            query: args.query,
            granularity: args.granularity ?? "medium",
            include_depth: args.include_depth ?? false,
            max_crops: args.max_crops ?? 2,
          });

          const cropNotes = res.crops.map((c) => ({
            filename: c.filename,
            reason: c.reason,
            bbox_norm: c.bbox_norm,
          }));

          return {
            content: [
              {
                type: "text",
                text: JSON.stringify(
                  { ...res.summary, attached_crops: cropNotes },
                  null,
                  2
                ),
              },
              jpegContent(res.overlay_b64, "overlay.jpg"),
              ...res.crops.map((c) => jpegContent(c.data_b64, c.filename)),
            ],
            metadata: { title: `Vision inspect: ${path.basename(absPath)}` },
          };
        },
      });

      tools.add({
        name: "vision_regroup",
        description:
          "Re-cut a previously inspected image's cached merge tree at a coarser or finer granularity on CPU (zero GPU rerun). Returns an updated Set-of-Mark overlay and region table.",
        input: {
          type: "object",
          properties: {
            path: { type: "string", description: "Path to the previously inspected image" },
            granularity: {
              type: "string",
              enum: ["coarse", "medium", "fine"],
              description: "Target preset granularity (default: fine)",
            },
            tau: {
              type: "number",
              minimum: 0.05,
              maximum: 0.95,
              description: "Optional explicit cosine affinity threshold in (0.05, 0.95)",
            },
          },
          required: ["path"],
        },
        async execute(raw) {
          const args = raw as {
            path: string;
            granularity?: "coarse" | "medium" | "fine";
            tau?: number;
          };
          const absPath = resolveImagePath(args.path, workDir);
          const res = await client.call<RegroupResult>("regroup", {
            path: absPath,
            granularity: args.granularity ?? "fine",
            tau: args.tau,
          });

          return {
            content: [
              { type: "text", text: JSON.stringify(res.summary, null, 2) },
              jpegContent(res.overlay_b64, "overlay_regrouped.jpg"),
            ],
            metadata: {
              title: `Vision regroup (${args.tau ?? args.granularity ?? "fine"}): ${path.basename(absPath)}`,
            },
          };
        },
      });

      tools.add({
        name: "vision_crop",
        description:
          "Slice a native full-resolution crop of a specific group or component ID (for example G4 or G4a) from the original image.",
        input: {
          type: "object",
          properties: {
            path: { type: "string", description: "Path to the image file" },
            group_id: {
              type: "string",
              description: "Group or split-component ID from vision_inspect (e.g. G3, G4a)",
            },
          },
          required: ["path", "group_id"],
        },
        async execute(raw) {
          const args = raw as { path: string; group_id: string };
          const absPath = resolveImagePath(args.path, workDir);
          const res = await client.call<CropResult>("crop", {
            path: absPath,
            group_id: args.group_id,
          });

          return {
            content: [
              {
                type: "text",
                text: JSON.stringify(
                  { id: res.id, bbox_norm: res.bbox_norm, filename: res.filename },
                  null,
                  2
                ),
              },
              jpegContent(res.data_b64, res.filename),
            ],
            metadata: { title: `Vision crop ${res.id}: ${path.basename(absPath)}` },
          };
        },
      });

      tools.add({
        name: "vision_match_views",
        description:
          "Match semantic groups across 2 or more camera views of the same 3D space or object. Returns color-matched overlays with consistent Obj-K IDs and a cross-view visibility table.",
        input: {
          type: "object",
          properties: {
            paths: {
              type: "array",
              items: { type: "string" },
              minItems: 2,
              maxItems: 6,
              description: "Ordered list of 2 to 6 camera view image paths",
            },
            granularity: {
              type: "string",
              enum: ["coarse", "medium", "fine"],
              description: "Grouping granularity per view (default: medium)",
            },
            similarity_threshold: {
              type: "number",
              minimum: 0.4,
              maximum: 0.95,
              description: "Minimum cosine similarity to link objects across views (default: 0.68)",
            },
          },
          required: ["paths"],
        },
        async execute(raw) {
          const args = raw as {
            paths: string[];
            granularity?: "coarse" | "medium" | "fine";
            similarity_threshold?: number;
          };
          const absPaths = args.paths.map((p) => resolveImagePath(p, workDir));
          const res = await client.call<MatchViewsResult>("match_views", {
            paths: absPaths,
            granularity: args.granularity ?? "medium",
            similarity_threshold: args.similarity_threshold ?? 0.68,
          });

          return {
            content: [
              { type: "text", text: JSON.stringify(res.summary, null, 2) },
              ...res.overlays.map((o) => jpegContent(o.data_b64, o.filename)),
            ],
            metadata: { title: `Vision match views (${absPaths.length} frames)` },
          };
        },
      });
    });

    return async () => {
      await registration.dispose();
      await client.dispose();
    };
  },
});

export default openVisionPlugin;
