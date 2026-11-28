import { spawn, type ChildProcessWithoutNullStreams } from "node:child_process";
import fs from "node:fs";
import os from "node:os";
import path from "node:path";
import readline from "node:readline";

function resolveUvBin(): string {
  if (process.env.VISION_UV_BIN) {
    return process.env.VISION_UV_BIN;
  }
  const candidates = [
    path.join(os.homedir(), ".local", "bin", "uv"),
    path.join(os.homedir(), ".cargo", "bin", "uv"),
    "/opt/homebrew/bin/uv",
    "/usr/local/bin/uv",
  ];
  for (const candidate of candidates) {
    if (fs.existsSync(candidate)) {
      return candidate;
    }
  }
  return "uv";
}

interface PendingRequest {
  resolve: (value: unknown) => void;
  reject: (reason: Error) => void;
  timer: ReturnType<typeof setTimeout>;
}

interface RpcResponse {
  id: number;
  ok: boolean;
  result?: unknown;
  error?: string;
}

export class SidecarClient {
  private readonly sidecarDir: string;
  private proc: ChildProcessWithoutNullStreams | null = null;
  private nextId = 1;
  private readonly pending = new Map<number, PendingRequest>();

  constructor(sidecarDir: string) {
    this.sidecarDir = sidecarDir;
  }

  private ensureStarted(): ChildProcessWithoutNullStreams {
    if (this.proc && !this.proc.killed && this.proc.exitCode === null) {
      return this.proc;
    }

    const uvBin = resolveUvBin();
    const child = spawn(
      uvBin,
      ["run", "--directory", this.sidecarDir, "python", "-m", "vision_sidecar.server"],
      {
        stdio: ["pipe", "pipe", "pipe"],
        env: { ...process.env },
      }
    );

    // Drain stderr so torch/transformers warnings never fill the pipe buffer.
    child.stderr.resume();

    const rl = readline.createInterface({ input: child.stdout });
    rl.on("line", (line) => {
      const trimmed = line.trim();
      if (!trimmed) return;
      try {
        const msg = JSON.parse(trimmed) as RpcResponse;
        const entry = this.pending.get(msg.id);
        if (!entry) return;
        clearTimeout(entry.timer);
        this.pending.delete(msg.id);
        if (msg.ok) {
          entry.resolve(msg.result);
        } else {
          entry.reject(new Error(msg.error || "Sidecar returned an error"));
        }
      } catch (err) {
        // Ignore non-JSON stdout noise
      }
    });

    child.on("exit", (code, signal) => {
      const err = new Error(
        `Vision sidecar exited unexpectedly (code=${code}, signal=${signal})`
      );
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

  warmup(): void {
    try {
      this.ensureStarted();
    } catch {
      // Ignore eager warmup failures; call() will surface errors if invoked.
    }
  }

  async call<T>(
    method: string,
    params: Record<string, unknown> = {},
    timeoutMs = 120_000
  ): Promise<T> {
    const child = this.ensureStarted();
    const id = this.nextId++;

    return new Promise<T>((resolve, reject) => {
      const timer = setTimeout(() => {
        this.pending.delete(id);
        reject(new Error(`Vision sidecar timed out on '${method}' after ${timeoutMs}ms`));
      }, timeoutMs);

      this.pending.set(id, {
        resolve: (v) => resolve(v as T),
        reject,
        timer,
      });

      const payload = JSON.stringify({ id, method, params }) + "\n";
      child.stdin.write(payload, (err) => {
        if (err) {
          clearTimeout(timer);
          this.pending.delete(id);
          reject(err);
        }
      });
    });
  }

  async dispose(): Promise<void> {
    const child = this.proc;
    this.proc = null;
    if (!child || child.killed) return;
    child.stdin.end();
    child.kill("SIGTERM");
  }
}
