import { readFile } from "node:fs/promises";
import path from "node:path";
import { afterEach, beforeEach, describe, expect, it, vi } from "vitest";
import type { Conversation, Turn } from "../shared/types.js";
import { loadConversations, saveConversations } from "../src/lib/storage.js";

function makeTurn(id: string, overrides: Partial<Turn> = {}): Turn {
  return {
    id,
    speaker: "them",
    createdAt: "2026-12-14T00:00:00.000Z",
    sinhalaText: `ආයුබෝවන් ${id}`,
    englishText: `Hello ${id}`,
    status: "ready",
    ...overrides
  };
}

function makeConversation(
  id: string,
  updatedAt: string,
  turns: Turn[]
): Conversation {
  return {
    id,
    title: `Conversation ${id}`,
    startedAt: updatedAt,
    updatedAt,
    defaultRegister: "polite",
    turns
  };
}

class MemoryStorage {
  private store = new Map<string, string>();
  public maxBytes: number | null = null;
  public quotaErrorFactory: () => unknown = () => {
    const err = new Error("Storage quota exceeded");
    err.name = "QuotaExceededError";
    return err;
  };
  public forceError: unknown = null;

  getItem(key: string): string | null {
    return this.store.get(key) ?? null;
  }

  setItem(key: string, value: string): void {
    if (this.forceError) {
      throw this.forceError;
    }
    if (this.maxBytes !== null && value.length > this.maxBytes) {
      throw this.quotaErrorFactory();
    }
    this.store.set(key, value);
  }

  removeItem(key: string): void {
    this.store.delete(key);
  }

  clear(): void {
    this.store.clear();
  }
}

describe("Phase 5 storage resilience", () => {
  let mockStorage: MemoryStorage;

  beforeEach(() => {
    mockStorage = new MemoryStorage();
    vi.stubGlobal("localStorage", mockStorage);
  });

  afterEach(() => {
    vi.unstubAllGlobals();
  });

  it("returns { ok: true } when saving succeeds without hitting quota", () => {
    const conv = makeConversation("c1", "2026-12-14T10:00:00.000Z", [
      makeTurn("t1")
    ]);
    const res = saveConversations([conv]);
    expect(res).toEqual({ ok: true });
    expect(loadConversations()).toHaveLength(1);
  });

  it("progressively prunes oldest turns from oldest conversations on QuotaExceededError", () => {
    const oldConv = makeConversation("old", "2026-12-13T10:00:00.000Z", [
      makeTurn("old-1", { sinhalaText: "අ".repeat(400), englishText: "A".repeat(400) }),
      makeTurn("old-2", { sinhalaText: "ආ".repeat(400), englishText: "B".repeat(400) })
    ]);
    const newConv = makeConversation("new", "2026-12-14T10:00:00.000Z", [
      makeTurn("new-1", { sinhalaText: "ඉ".repeat(200), englishText: "C".repeat(200) }),
      makeTurn("new-2", { sinhalaText: "ඊ".repeat(200), englishText: "D".repeat(200) })
    ]);

    const fullSize = JSON.stringify([newConv, oldConv]).length;
    const newestOnlySize = JSON.stringify([newConv]).length;
    // Allow enough space for newest conversation + part of oldConv, forcing pruning
    mockStorage.maxBytes = Math.floor((fullSize + newestOnlySize) / 2);

    const res = saveConversations([oldConv, newConv]);
    expect(res).toEqual({ ok: true, pruned: true });

    // Caller's input arrays must not be mutated
    expect(oldConv.turns).toHaveLength(2);
    expect(newConv.turns).toHaveLength(2);

    const saved = loadConversations();
    expect(saved[0]?.id).toBe("new");
    expect(saved[0]?.turns.map((t) => t.id)).toEqual(["new-1", "new-2"]);
  });

  it("detects quota errors by DOMException code 22, code 1014, or /quota/i message", () => {
    const conv = makeConversation("c1", "2026-12-14T10:00:00.000Z", [
      makeTurn("t1", { englishText: "x".repeat(300) }),
      makeTurn("t2", { englishText: "y".repeat(50) })
    ]);
    const singleTurnSize = JSON.stringify([
      { ...conv, turns: [conv.turns[1]!] }
    ]).length;
    mockStorage.maxBytes = singleTurnSize + 10;

    for (const factory of [
      () => ({ code: 22 }),
      () => ({ code: 1014 }),
      () => new Error("The quota has been exceeded.")
    ]) {
      mockStorage.clear();
      mockStorage.quotaErrorFactory = factory;
      const res = saveConversations([conv]);
      expect(res).toEqual({ ok: true, pruned: true });
      const saved = loadConversations();
      expect(saved[0]?.turns.map((t) => t.id)).toEqual(["t2"]);
    }
  });

  it("returns { ok: false, error } without throwing when quota still fails after max pruning", () => {
    const conv = makeConversation("c1", "2026-12-14T10:00:00.000Z", [
      makeTurn("t1"),
      makeTurn("t2")
    ]);
    mockStorage.maxBytes = 10; // Too small even for 1 turn

    const res = saveConversations([conv]);
    expect(res.ok).toBe(false);
    expect(res.error).toMatch(/quota/i);
  });

  it("returns { ok: false, error } without throwing on non-quota storage errors", () => {
    const conv = makeConversation("c1", "2026-12-14T10:00:00.000Z", [
      makeTurn("t1")
    ]);
    mockStorage.forceError = new Error("SecurityError: storage disabled");

    const res = saveConversations([conv]);
    expect(res.ok).toBe(false);
    expect(res.error).toContain("SecurityError");
  });

  it("recovers turns stuck in transcribing or translating on loadConversations()", () => {
    const conv = makeConversation("c1", "2026-12-14T10:00:00.000Z", [
      makeTurn("t-ready", { status: "ready" }),
      makeTurn("t-transcribing", {
        status: "transcribing",
        sinhalaText: "",
        englishText: ""
      }),
      makeTurn("t-translating", {
        status: "translating",
        sinhalaText: "කොහොමද?",
        englishText: ""
      }),
      makeTurn("t-error", {
        status: "error",
        errorMessage: "Network timeout"
      })
    ]);
    mockStorage.setItem("st_conversations_v1", JSON.stringify([conv]));

    const loaded = loadConversations();
    const turns = loaded[0]!.turns;
    expect(turns[0]?.status).toBe("ready");
    expect(turns[1]?.status).toBe("error");
    expect(turns[1]?.errorMessage).toBe("Interrupted before completion");
    expect(turns[2]?.status).toBe("error");
    expect(turns[2]?.errorMessage).toBe("Interrupted before completion");
    expect(turns[2]?.sinhalaText).toBe("කොහොමද?");
    expect(turns[3]?.status).toBe("error");
    expect(turns[3]?.errorMessage).toBe("Network timeout");
  });
});

describe("Phase 5 one-tap retry & storage warning wiring", () => {
  it("wires inline Retry button on failed turns in ConversationScreen", async () => {
    const src = await readFile(
      path.resolve("src/components/ConversationScreen.tsx"),
      "utf8"
    );
    expect(src).toContain("onRetryTurn?: (turn: Turn) => void;");
    expect(src).toContain("isThem && isError && turn.sinhalaText");
    expect(src).toContain("e.stopPropagation();");
    expect(src).toContain("onRetryTurn?.(turn);");
    expect(src).toContain("<span>Retry</span>");
    expect(src).toContain("{!isTranslating && !isError && (");
  });

  it("wires handleRetryTurn, conditional userEdited, and storage warning banner in App.tsx", async () => {
    const src = await readFile(path.resolve("src/App.tsx"), "utf8");
    expect(src).toContain("const handleRetryTurn = async (turn: Turn) =>");
    expect(src).toContain("onRetryTurn={(t) => void handleRetryTurn(t)}");
    expect(src).toContain("editedSinhala.trim() !== t.sinhalaText.trim()");
    expect(src).toContain("userEdited: didEditSinhala ? true : t.userEdited");
    expect(src).toContain("const result = saveConversations(conversations);");
    expect(src).toContain("storageWarning");
    expect(src).toContain('aria-label="Dismiss storage warning"');
  });
});
