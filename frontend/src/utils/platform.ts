// Keyboard-shortcut labels: ⌘/⌥/⇧ glyphs on Apple devices, Ctrl/Alt/Shift elsewhere.
const platformHint =
  typeof navigator === "undefined"
    ? ""
    : (navigator as Navigator & { userAgentData?: { platform?: string } }).userAgentData?.platform ||
      navigator.platform ||
      navigator.userAgent;

export const IS_APPLE = /Mac|iPhone|iPad|iPod/i.test(platformHint);

/** Primary modifier + key, e.g. modKey("K") → "⌘K" on macOS, "Ctrl+K" elsewhere. */
export const modKey = (key: string) => (IS_APPLE ? `⌘${key}` : `Ctrl+${key}`);

/** Shift + primary modifier + key, e.g. "⇧⌘Z" on macOS, "Ctrl+Shift+Z" elsewhere. */
export const shiftModKey = (key: string) => (IS_APPLE ? `⇧⌘${key}` : `Ctrl+Shift+${key}`);

/** Name of the "peek" modifier key (Option on macOS, Alt elsewhere). */
export const ALT_KEY = IS_APPLE ? "⌥" : "Alt";
