import crypto from "node:crypto";
import type { IncomingMessage } from "node:http";

export const MAX_AUDIO_BYTES = 4 * 1024 * 1024;
export const MAX_JSON_BYTES = 256 * 1024;

export function verifyAccessCode(
  provided: string | undefined,
  expected: string | undefined
): boolean {
  const cleanExpected = expected?.trim();
  if (!cleanExpected) {
    return true;
  }
  const cleanProvided = provided?.trim();
  if (!cleanProvided) {
    return false;
  }

  const expectedHash = crypto.createHash("sha256").update(cleanExpected).digest();
  const providedHash = crypto.createHash("sha256").update(cleanProvided).digest();
  return crypto.timingSafeEqual(expectedHash, providedHash);
}

export function getClientIp(req: IncomingMessage): string {
  const fwd = req.headers["x-forwarded-for"];
  if (typeof fwd === "string" && fwd.trim()) {
    return fwd.split(",")[0]!.trim();
  }
  if (Array.isArray(fwd) && fwd[0]) {
    return fwd[0].split(",")[0]!.trim();
  }
  return req.socket?.remoteAddress || "unknown";
}

export class RateLimiter {
  private readonly maxRequests: number;
  private readonly windowMs: number;
  private readonly cleanupIntervalMs: number;
  private readonly buckets = new Map<string, number[]>();
  private lastCleanupMs = Number.NEGATIVE_INFINITY;

  constructor(maxRequests = 60, windowMs = 60_000, cleanupIntervalMs = windowMs) {
    this.maxRequests = maxRequests;
    this.windowMs = windowMs;
    this.cleanupIntervalMs = cleanupIntervalMs;
  }

  get size(): number {
    return this.buckets.size;
  }

  check(key: string, nowMs = Date.now()): { allowed: boolean; retryAfterSec: number } {
    const cutoff = nowMs - this.windowMs;
    const prev = (this.buckets.get(key) ?? []).filter((ts) => ts > cutoff);

    if (prev.length >= this.maxRequests) {
      const oldest = prev[0]!;
      const retryAfterSec = Math.max(1, Math.ceil((oldest + this.windowMs - nowMs) / 1000));
      this.buckets.set(key, prev);
      return { allowed: false, retryAfterSec };
    }

    prev.push(nowMs);
    this.buckets.set(key, prev);

    // Opportunistic cleanup to keep memory bounded in long-lived dev processes,
    // throttled by cleanupIntervalMs so high-cardinality traffic avoids O(N) scans per call.
    if (
      this.buckets.size > 500 &&
      nowMs - this.lastCleanupMs >= this.cleanupIntervalMs
    ) {
      this.lastCleanupMs = nowMs;
      for (const [bucketKey, timestamps] of this.buckets.entries()) {
        if (timestamps.every((ts) => ts <= cutoff)) {
          this.buckets.delete(bucketKey);
        }
      }
    }

    return { allowed: true, retryAfterSec: 0 };
  }
}
