import type { ConeNode, TokenSpan } from "../types";

export interface CollapsedForkNode {
  tokenId: number;
  text: string;
  prob: number;
  cumProb: number;
  /** Every token folded into this chip, in order. */
  tokens: TokenSpan[];
  children: CollapsedForkNode[];
}

function toTokenSpan(node: ConeNode): TokenSpan {
  return {
    tokenId: node.tokenId,
    text: node.text,
    tokenStr: node.text,
    logprob: node.logprob,
    prob: node.prob,
    entropy: node.entropy ?? 0,
    topK: [],
  };
}

/**
 * Collapse obvious single-child high-confidence chains (e.g. " " -> "captain" -> "'s")
 * into readable phrases so every visible branch is an actual creative fork.
 * The folded tokens are kept on the node: a chip's text can span several
 * tokens, and branching from it must reproduce all of them, not just the first.
 */
export function collapseForkNode(node: ConeNode): CollapsedForkNode {
  let cur = node;
  let text = cur.text;
  let prob = cur.prob;
  let cumProb = cur.cumProb;
  const tokens = [toTokenSpan(cur)];

  while (cur.children.length === 1) {
    const only = cur.children[0];
    const trivialSelf = text.trim().length === 0;
    if (only.prob >= 0.82 || (trivialSelf && only.prob >= 0.55)) {
      text += only.text;
      prob = prob * only.prob;
      cumProb = only.cumProb;
      tokens.push(toTokenSpan(only));
      cur = only;
    } else {
      break;
    }
  }

  return {
    tokenId: node.tokenId,
    text,
    prob,
    cumProb,
    tokens,
    children: cur.children.map(collapseForkNode),
  };
}

/**
 * The full token path a cone chip stands for: its ancestors' tokens plus its
 * own. Branching from a nested chip (e.g. "Zealand" under "New") must keep
 * the intervening tokens, since the displayed probability was computed with
 * that whole context.
 */
export function coneClickPath(
  ancestors: TokenSpan[],
  node: CollapsedForkNode
): TokenSpan[] {
  return [...ancestors, ...node.tokens];
}
