# opencode-plugins

Plugins for [OpenCode](https://opencode.ai).

## `vision-hierarchy`

A local vision preprocessing plugin inspired by Hierarchical Diffusion Transformers (HiT, [arXiv:2611.22962](https://arxiv.org/abs/2611.22962)). It runs locally on Apple Silicon (MPS), CUDA, or CPU and returns standard PNG overlays, native-resolution crops, and compact JSON tables so any hosted vision model (Claude, Gemini, GPT) gets structured 2D and 3D cues without modifying or retraining the model.

### Install

Prerequisites: [uv](https://docs.astral.sh/uv/) installed on your machine (the Python environment and dependencies are provisioned automatically by `uv` on first tool call).

```bash
opencode plugin add github:enkay01/opencode-plugins
```

### Default released model stack

- Dense patch encoder: `facebook/dinov3-vits16-pretrain-lvd1689m` (automatically falls back to ungated `facebook/dinov2-with-registers-small` if Hugging Face authentication is not configured).
- Text-to-region grounding: `IDEA-Research/grounding-dino-tiny` (pure PyTorch via `transformers`).
- Optional relative depth: `depth-anything/Depth-Anything-V2-Small-hf` (lazy-loaded only when `include_depth: true`).

The encoder sits behind the `PatchEncoderBackend` protocol in `plugins/vision-hierarchy/sidecar/vision_sidecar/backends/encoder.py`, so HiT weights can replace DINO without changing the clustering, rendering, or TypeScript plugin code.

### Tools exposed to OpenCode

- `vision_inspect(path, query?, granularity?, include_depth?, max_crops?)`: Encodes an image, builds a cached average-linkage merge tree, detects split-object occlusion bridges, spotlights optional query matches, and returns a Set-of-Mark PNG overlay, high-res crops, and a JSON region table.
- `vision_regroup(path, granularity?, tau?)`: Re-cuts the cached merge tree on CPU (no GPU rerun) at coarser or finer granularity.
- `vision_crop(path, group_id)`: Slices a native-resolution crop for any group or split component ID (such as `G4` or `G4a`).
- `vision_match_views(paths, granularity?, similarity_threshold?)`: Matches groups across 2 to 6 camera views via pooled cosine affinity and returns color-matched overlays with consistent `Obj-K` IDs and a visibility table.

### Configuration (optional environment variables)

- `VISION_ENCODER_MODEL`: Override the dense patch encoder Hugging Face ID.
- `VISION_GROUNDING_MODEL`: Override the zero-shot grounding model ID.
- `VISION_DEPTH_MODEL`: Override the depth model ID.
- `VISION_DEVICE`: Force `mps`, `cuda`, or `cpu` (auto-detected by default).
- `VISION_UV_BIN`: Explicit path to the `uv` binary.
- `HF_TOKEN`: Optional Hugging Face token if using gated DINOv3 checkpoints.

### Local development

```bash
bun install
bun run plugin:typecheck
bun run plugin:build
bun run --cwd plugins/vision-hierarchy sidecar:sync
bun run --cwd plugins/vision-hierarchy test:python
```
