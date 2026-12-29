// rnn_dev/New_tokenizer.ts

import * as fs from "node:fs";
import * as path from "node:path";

export type TokenizerMode = "bpe" | "whitespace";

export interface Tokenizer {
  mode: TokenizerMode;
  vocab: string[];
  tokenToIndex: Map<string, number>;
  indexToToken: string[];
  merges: string[];
  mergeRanks: Map<string, number>;
  padId: number;
  unkId: number;
  bosId: number;
  eosId: number;
  nlId: number;
  vocabSize: number;
}

const SPECIAL_TOKENS = ["[PAD]", "[UNK]", "[BOS]", "[EOS]", "[NL]"];
const WORD_END = "</w>";

function splitWords(text: string): string[] {
  const trimmed = text.trim();
  if (!trimmed) {
    return [];
  }
  return trimmed.split(/\s+/);
}

function wordToInitialSymbols(word: string): string[] {
  const chars = Array.from(word);
  if (chars.length === 0) {
    return [];
  }
  chars[chars.length - 1] = chars[chars.length - 1] + WORD_END;
  return chars;
}

function applyMerge(symbols: string[], left: string, right: string): string[] {
  if (symbols.length < 2) {
    return symbols;
  }

  const merged = left + right;
  const next: string[] = [];
  let i = 0;

  while (i < symbols.length) {
    if (
      i < symbols.length - 1 &&
      symbols[i] === left &&
      symbols[i + 1] === right
    ) {
      next.push(merged);
      i += 2;
    } else {
      next.push(symbols[i]);
      i += 1;
    }
  }

  return next;
}

export function bpeTrain(
  corpusPath: string,
  maxVocabSize = 512
): Tokenizer {
  const text = fs.readFileSync(corpusPath, "utf8").replace(/^\s*===\s*$/gm, "");
  const words = splitWords(text);

  const wordFreqs = new Map<string, { symbols: string[]; count: number }>();
  const baseSymbols = new Set<string>();

  // Seed printable ASCII characters (both standalone and word-final) so prompts stay OOV-free.
  for (let code = 33; code <= 126; code++) {
    const ch = String.fromCharCode(code);
    baseSymbols.add(ch);
    baseSymbols.add(ch + WORD_END);
  }

  for (const word of words) {
    const symbols = wordToInitialSymbols(word);
    for (const sym of symbols) {
      baseSymbols.add(sym);
    }
    const existing = wordFreqs.get(word);
    if (existing) {
      existing.count += 1;
    } else {
      wordFreqs.set(word, { symbols, count: 1 });
    }
  }

  const vocab = [...SPECIAL_TOKENS];
  const tokenToIndex = new Map<string, number>();
  for (let i = 0; i < SPECIAL_TOKENS.length; i++) {
    tokenToIndex.set(SPECIAL_TOKENS[i], i);
  }

  for (const sym of Array.from(baseSymbols).sort()) {
    if (vocab.length >= maxVocabSize) {
      break;
    }
    if (!tokenToIndex.has(sym)) {
      tokenToIndex.set(sym, vocab.length);
      vocab.push(sym);
    }
  }

  const merges: string[] = [];
  const mergeRanks = new Map<string, number>();
  let activeEntries = Array.from(wordFreqs.values()).filter((e) => e.symbols.length > 1);

  while (vocab.length < maxVocabSize && activeEntries.length > 0) {
    const pairCounts = new Map<string, number>();

    for (const entry of activeEntries) {
      const syms = entry.symbols;
      const count = entry.count;
      for (let i = 0; i < syms.length - 1; i++) {
        const pairKey = `${syms[i]}\u0000${syms[i + 1]}`;
        pairCounts.set(pairKey, (pairCounts.get(pairKey) ?? 0) + count);
      }
    }

    let bestPair: string | null = null;
    let bestCount = 1; // Only merge pairs occurring at least twice

    for (const [pairKey, count] of pairCounts.entries()) {
      if (count > bestCount) {
        bestCount = count;
        bestPair = pairKey;
      }
    }

    if (!bestPair) {
      break;
    }

    const [left, right] = bestPair.split("\u0000");
    const mergedToken = left + right;
    const mergeRule = `${left} ${right}`;

    mergeRanks.set(mergeRule, merges.length);
    merges.push(mergeRule);

    if (!tokenToIndex.has(mergedToken)) {
      tokenToIndex.set(mergedToken, vocab.length);
      vocab.push(mergedToken);
    }

    const nextActive: typeof activeEntries = [];
    for (const entry of activeEntries) {
      const syms = entry.symbols;
      let hasPair = false;
      for (let i = 0; i < syms.length - 1; i++) {
        if (syms[i] === left && syms[i + 1] === right) {
          hasPair = true;
          break;
        }
      }
      if (hasPair) {
        entry.symbols = applyMerge(syms, left, right);
      }
      if (entry.symbols.length > 1) {
        nextActive.push(entry);
      }
    }
    activeEntries = nextActive;
  }

  return {
    mode: "bpe",
    vocab,
    tokenToIndex,
    indexToToken: vocab.slice(),
    merges,
    mergeRanks,
    padId: 0,
    unkId: 1,
    bosId: 2,
    eosId: 3,
    nlId: 4,
    vocabSize: vocab.length,
  };
}

export function buildTokenizer(
  corpusPath: string,
  maxVocabSize = 512
): Tokenizer {
  return bpeTrain(corpusPath, maxVocabSize);
}

export function saveTokenizer(
  tokenizer: Tokenizer,
  directory: string
): void {
  fs.mkdirSync(directory, { recursive: true });

  const vocabPath = path.join(directory, "vocab.json");
  const mergesPath = path.join(directory, "merges.txt");
  const metaPath = path.join(directory, "meta.json");

  fs.writeFileSync(
    vocabPath,
    JSON.stringify(tokenizer.vocab, null, 2),
    "utf8"
  );

  fs.writeFileSync(
    mergesPath,
    tokenizer.merges.join("\n"),
    "utf8"
  );

  const meta = {
    mode: tokenizer.mode,
    padId: tokenizer.padId,
    unkId: tokenizer.unkId,
    bosId: tokenizer.bosId,
    eosId: tokenizer.eosId,
    nlId: tokenizer.nlId,
    vocabSize: tokenizer.vocabSize,
  };

  fs.writeFileSync(
    metaPath,
    JSON.stringify(meta, null, 2),
    "utf8"
  );
}

export function loadTokenizer(directory: string): Tokenizer {
  const vocabPath = path.join(directory, "vocab.json");
  const mergesPath = path.join(directory, "merges.txt");
  const metaPath = path.join(directory, "meta.json");

  const vocab = JSON.parse(
    fs.readFileSync(vocabPath, "utf8")
  ) as string[];

  const meta = JSON.parse(
    fs.readFileSync(metaPath, "utf8")
  ) as {
    mode?: TokenizerMode;
    padId: number;
    unkId: number;
    bosId: number;
    eosId: number;
    nlId?: number;
    vocabSize: number;
  };

  const merges = fs.existsSync(mergesPath)
    ? fs
        .readFileSync(mergesPath, "utf8")
        .split(/\r?\n/)
        .filter((line) => line.length > 0)
    : [];

  const mergeRanks = new Map<string, number>();
  for (let i = 0; i < merges.length; i++) {
    mergeRanks.set(merges[i], i);
  }

  const tokenToIndex = new Map<string, number>();
  for (let i = 0; i < vocab.length; i++) {
    tokenToIndex.set(vocab[i], i);
  }

  const mode: TokenizerMode =
    meta.mode ?? (merges.length > 0 ? "bpe" : "whitespace");

  return {
    mode,
    vocab,
    tokenToIndex,
    indexToToken: vocab.slice(),
    merges,
    mergeRanks,
    padId: meta.padId,
    unkId: meta.unkId,
    bosId: meta.bosId,
    eosId: meta.eosId,
    nlId: meta.nlId ?? tokenToIndex.get("[NL]") ?? -1,
    vocabSize: meta.vocabSize,
  };
}

function encodeBPEWord(tokenizer: Tokenizer, word: string): number[] {
  let symbols = wordToInitialSymbols(word);

  while (symbols.length >= 2) {
    let bestRank = Infinity;
    let bestPair: [string, string] | null = null;

    for (let i = 0; i < symbols.length - 1; i++) {
      const rule = `${symbols[i]} ${symbols[i + 1]}`;
      const rank = tokenizer.mergeRanks.get(rule);
      if (rank !== undefined && rank < bestRank) {
        bestRank = rank;
        bestPair = [symbols[i], symbols[i + 1]];
      }
    }

    if (!bestPair) {
      break;
    }

    symbols = applyMerge(symbols, bestPair[0], bestPair[1]);
  }

  return symbols.map((sym) => tokenizer.tokenToIndex.get(sym) ?? tokenizer.unkId);
}

export function encodeLineWords(
  tokenizer: Tokenizer,
  lineText: string
): number[] {
  const words = splitWords(lineText);
  const ids: number[] = [];
  if (tokenizer.mode === "bpe") {
    for (const word of words) {
      ids.push(...encodeBPEWord(tokenizer, word));
    }
  } else {
    for (const word of words) {
      ids.push(tokenizer.tokenToIndex.get(word) ?? tokenizer.unkId);
    }
  }
  return ids;
}

export function encodeText(
  tokenizer: Tokenizer,
  text: string,
  addEos = true
): number[] {
  const rawLines = text.split(/\r?\n/);
  const ids: number[] = [tokenizer.bosId];

  for (let lineIdx = 0; lineIdx < rawLines.length; lineIdx++) {
    ids.push(...encodeLineWords(tokenizer, rawLines[lineIdx]));

    if (lineIdx < rawLines.length - 1 && tokenizer.nlId >= 0) {
      ids.push(tokenizer.nlId);
    }
  }

  if (addEos) {
    ids.push(tokenizer.eosId);
  }

  return ids;
}

export function encodePrompt(
  tokenizer: Tokenizer,
  text: string
): number[] {
  return encodeText(tokenizer, text, false);
}

export function decodeTokens(
  tokenizer: Tokenizer,
  tokenIds: number[]
): string {
  const pieces: string[] = [];

  for (const id of tokenIds) {
    if (
      id === tokenizer.padId ||
      id === tokenizer.bosId ||
      id === tokenizer.eosId
    ) {
      continue;
    }

    if (id === tokenizer.nlId) {
      pieces.push("\n");
      continue;
    }

    const token = tokenizer.indexToToken[id] ?? "[UNK]";
    if (tokenizer.mode === "bpe") {
      pieces.push(token);
    } else {
      pieces.push(token + " ");
    }
  }

  if (tokenizer.mode === "bpe") {
    return pieces
      .join("")
      .replaceAll(WORD_END, " ")
      .replace(/ *\n */g, "\n")
      .trim();
  }

  return pieces.join("").trim();
}
