import path from "node:path";
import { fileURLToPath } from "node:url";
import { tool, type Plugin, type ToolAttachment } from "@opencode-ai/plugin";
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

function pngAttachment(base64: string, filename: string): ToolAttachment {
  return {
    type: "file",
    mime: "image/png",
    url: `data:image/png;base64,${base64}`,
    filename,
  };
}

export const VisionHierarchyPlugin: Plugin = async () => {
  const client = new SidecarClient(resolveSidecarDir());

  return {
    tool: {
      vision_inspect: tool({
        description:
          "Analyze an image with a local hierarchical vision encoder (DINOv3/DINOv2 + GroundingDINO + optional Depth Anything V2). Returns a Set-of-Mark overlay PNG, auto-crops of query-matched or dense regions, and a structured region/occlusion table.",
        args: {
          path: tool.schema.string().describe("Path to the image file"),
          query: tool.schema
            .string()
            .optional()
            .describe("Optional text query or comma-separated objects to spotlight and crop"),
          granularity: tool.schema
            .enum(["coarse", "medium", "fine"])
            .optional()
            .describe("Initial grouping granularity (default: medium)"),
          include_depth: tool.schema
            .boolean()
            .optional()
            .describe("Estimate relative 3D depth per group (0=nearest, 1=farthest)"),
          max_crops: tool.schema
            .number()
            .int()
            .min(0)
            .max(4)
            .optional()
            .describe("Maximum number of native high-res crops to attach (default: 2)"),
        },
        async execute(args, context) {
          const absPath = resolveImagePath(args.path, context.directory);
          const res = await client.call<InspectResult>("inspect", {
            path: absPath,
            query: args.query,
            granularity: args.granularity ?? "medium",
            include_depth: args.include_depth ?? false,
            max_crops: args.max_crops ?? 2,
          });

          const attachments: ToolAttachment[] = [
            pngAttachment(res.overlay_b64, "overlay.png"),
            ...res.crops.map((c) => pngAttachment(c.data_b64, c.filename)),
          ];

          const cropNotes = res.crops.map((c) => ({
            filename: c.filename,
            reason: c.reason,
            bbox_norm: c.bbox_norm,
          }));

          return {
            title: `Vision inspect: ${path.basename(absPath)}`,
            output: JSON.stringify(
              { ...res.summary, attached_crops: cropNotes },
              null,
              2
            ),
            attachments,
          };
        },
      }),

      vision_regroup: tool({
        description:
          "Re-cut a previously inspected image's cached merge tree at a coarser or finer granularity on CPU (zero GPU rerun). Returns an updated Set-of-Mark overlay and region table.",
        args: {
          path: tool.schema.string().describe("Path to the previously inspected image"),
          granularity: tool.schema
            .enum(["coarse", "medium", "fine"])
            .optional()
            .describe("Target preset granularity (default: fine)"),
          tau: tool.schema
            .number()
            .min(0.05)
            .max(0.95)
            .optional()
            .describe("Optional explicit cosine affinity threshold in (0.05, 0.95)"),
        },
        async execute(args, context) {
          const absPath = resolveImagePath(args.path, context.directory);
          const res = await client.call<RegroupResult>("regroup", {
            path: absPath,
            granularity: args.granularity ?? "fine",
            tau: args.tau,
          });

          return {
            title: `Vision regroup (${args.tau ?? args.granularity ?? "fine"}): ${path.basename(absPath)}`,
            output: JSON.stringify(res.summary, null, 2),
            attachments: [pngAttachment(res.overlay_b64, "overlay_regrouped.png")],
          };
        },
      }),

      vision_crop: tool({
        description:
          "Slice a native full-resolution crop of a specific group or component ID (for example G4 or G4a) from the original image.",
        args: {
          path: tool.schema.string().describe("Path to the image file"),
          group_id: tool.schema
            .string()
            .describe("Group or split-component ID from vision_inspect (e.g. G3, G4a)"),
        },
        async execute(args, context) {
          const absPath = resolveImagePath(args.path, context.directory);
          const res = await client.call<CropResult>("crop", {
            path: absPath,
            group_id: args.group_id,
          });

          return {
            title: `Vision crop ${res.id}: ${path.basename(absPath)}`,
            output: JSON.stringify(
              { id: res.id, bbox_norm: res.bbox_norm, filename: res.filename },
              null,
              2
            ),
            attachments: [pngAttachment(res.data_b64, res.filename)],
          };
        },
      }),

      vision_match_views: tool({
        description:
          "Match semantic groups across 2 or more camera views of the same 3D space or object. Returns color-matched overlays with consistent Obj-K IDs and a cross-view visibility table.",
        args: {
          paths: tool.schema
            .array(tool.schema.string())
            .min(2)
            .max(6)
            .describe("Ordered list of 2 to 6 camera view image paths"),
          granularity: tool.schema
            .enum(["coarse", "medium", "fine"])
            .optional()
            .describe("Grouping granularity per view (default: medium)"),
          similarity_threshold: tool.schema
            .number()
            .min(0.4)
            .max(0.95)
            .optional()
            .describe("Minimum cosine similarity to link objects across views (default: 0.68)"),
        },
        async execute(args, context) {
          const absPaths = args.paths.map((p) =>
            resolveImagePath(p, context.directory)
          );
          const res = await client.call<MatchViewsResult>("match_views", {
            paths: absPaths,
            granularity: args.granularity ?? "medium",
            similarity_threshold: args.similarity_threshold ?? 0.68,
          });

          return {
            title: `Vision match views (${absPaths.length} frames)`,
            output: JSON.stringify(res.summary, null, 2),
            attachments: res.overlays.map((o) =>
              pngAttachment(o.data_b64, o.filename)
            ),
          };
        },
      }),
    },

    async dispose() {
      await client.dispose();
    },
  };
};

export default VisionHierarchyPlugin;
