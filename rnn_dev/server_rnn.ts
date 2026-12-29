import * as fs from "fs";
import path from "node:path";
import express from "express";
import helmet from "helmet";
import { Tensor } from "./OshpytTensor";
import { randomUUID } from "node:crypto";

const RNN_DEV_DIR = import.meta.dirname;
const PORT = Number(process.env.PORT ?? 3003);

type RnnMeta = {
  architecture: string;
  activation: string;
  negativeSlope: number;
  vocabulary: string[];
  vocabularySize: number;
  hiddenSize: number;
  maxGenerationTokens: number;
  epochs?: number;
  learningRate?: number;
  trainingSequences?: readonly (readonly string[])[];
};

type ChatRequest = {
  text?: unknown;
};

const MODEL_DIR = path.join(RNN_DEV_DIR, "models", "multi_v6_400_stable");

function loadMeta(): RnnMeta {
  const metaPath = path.join(MODEL_DIR, "rnn_meta.json");

  if (!fs.existsSync(metaPath)) {
    throw new Error(
      [
        "OSHPYT model metadata is missing.",
        `Expected: ${metaPath}`,
        "Update MODEL_DIR or restore the model artifacts.",
      ].join("\n")
    );
  }

  const raw = fs.readFileSync(metaPath, "utf8");
  const meta = JSON.parse(raw) as RnnMeta;

  if (
    !Array.isArray(meta.vocabulary) ||
    typeof meta.vocabularySize !== "number" ||
    typeof meta.hiddenSize !== "number" ||
    typeof meta.maxGenerationTokens !== "number"
  ) {
    throw new Error(`Invalid RNN metadata file: ${metaPath}`);
  }

  if (meta.vocabulary.length !== meta.vocabularySize) {
    throw new Error(
      `Metadata mismatch: vocabulary has ${meta.vocabulary.length} tokens, ` +
        `but vocabularySize is ${meta.vocabularySize}.`
    );
  }

  return meta;
}

function loadFloat32(fileName: string, elementCount: number): Float32Array {
  const buffer = fs.readFileSync(fileName);
  const expectedBytes = elementCount * Float32Array.BYTES_PER_ELEMENT;

  if (buffer.byteLength !== expectedBytes) {
    throw new Error(
      `${fileName}: expected ${expectedBytes} bytes, ` +
        `received ${buffer.byteLength}.`
    );
  }

  return new Float32Array(
    buffer.buffer.slice(
      buffer.byteOffset,
      buffer.byteOffset + buffer.byteLength
    )
  );
}

function zeros(size: number): Float32Array {
  return new Float32Array(size);
}

function oneHot(tokenId: number, vocabularySize: number): Float32Array {
  if (
    !Number.isInteger(tokenId) ||
    tokenId < 0 ||
    tokenId >= vocabularySize
  ) {
    throw new Error(`Invalid token ID: ${tokenId}`);
  }

  const values = zeros(vocabularySize);
  values[tokenId] = 1;
  return values;
}

function makeRow(values: Float32Array): Tensor {
  return Tensor.fromArray(values, 1, values.length);
}

function argmax(
  probabilities: Float32Array,
  forbidden = new Set<number>()
): number {
  let bestIndex = -1;
  let bestValue = -Infinity;

  for (let i = 0; i < probabilities.length; i++) {
    if (forbidden.has(i)) {
      continue;
    }

    if (probabilities[i] > bestValue) {
      bestValue = probabilities[i];
      bestIndex = i;
    }
  }

  if (bestIndex < 0) {
    throw new Error("No valid output token is available.");
  }

  return bestIndex;
}

type IntentNormalization = {
  tokens: string[] | null;
  source: "tokens" | "natural_language";
};

function normalizeUserIntent(text: string): IntentNormalization {
  const trimmed = text.trim();

  if (!trimmed) {
    return { tokens: null, source: "natural_language" };
  }

  const normalized = trimmed
    .toLowerCase()
    .replace(/[^a-z0-9\s_-]/g, " ")
    .replace(/\s+/g, " ")
    .trim();

  const hasWord = (word: string) =>
    normalized.split(/\s+/).includes(word);

  const hasPhrase = (phrase: string) =>
    normalized.includes(phrase);

  // ---------- COLORS ----------
  const colorMap: Record<string, string> = {
    red: "COLOR_RED",
    green: "COLOR_GREEN",
    blue: "COLOR_BLUE",
    yellow: "COLOR_YELLOW",
    purple: "COLOR_PURPLE",
    pink: "COLOR_PINK",
    orange: "COLOR_ORANGE",
    teal: "COLOR_TEAL",
    gray: "COLOR_GRAY",
    grey: "COLOR_GRAY",
    black: "COLOR_BLACK",
    white: "COLOR_WHITE",
  };

  const getColor = (): string | null => {
    for (const [word, token] of Object.entries(colorMap)) {
      if (hasWord(word)) return token;
    }
    return null;
  };

  // ---------- TEXT SEMANTICS ----------
  const getTextForButton = () => {
    if (hasWord("save")) return "TEXT_SAVE";
    if (hasWord("delete")) return "TEXT_DELETE";
    if (hasWord("submit")) return "TEXT_SUBMIT";
    if (hasWord("cancel")) return "TEXT_CANCEL";
    return null;
  };

  const getTextForAlert = () => {
    if (hasWord("warning") || hasWord("warn")) return "TEXT_WARNING";
    if (hasWord("success") || hasWord("ok") || hasWord("done")) return "TEXT_SUCCESS";
    if (hasWord("danger") || hasWord("error")) return "TEXT_DANGER";
    return null;
  };

  // ---------- COMPONENT DETECTION ----------

  // BUTTON
  if (hasWord("button")) {
    const color = getColor() ?? "COLOR_BLUE";
    const text = getTextForButton() ?? "TEXT_SAVE";
    return {
      tokens: ["BUTTON", color, text],
      source: "natural_language",
    };
  }

  // ALERT
  if (hasWord("alert") || hasWord("banner")) {
    const color = getColor() ?? "COLOR_YELLOW";
    const text = getTextForAlert() ?? "TEXT_WARNING";
    return {
      tokens: ["ALERT", color, text],
      source: "natural_language",
    };
  }

  // CONTACT FORM
  if (hasWord("form") || hasPhrase("contact us")) {
    const fields: string[] = [];

    if (hasWord("name") || hasPhrase("full name")) fields.push("FIELD_NAME");
    if (hasWord("email") || hasWord("e-mail")) fields.push("FIELD_EMAIL");
    if (hasWord("password") || hasWord("passcode")) fields.push("FIELD_PASSWORD");
    if (hasWord("username")) fields.push("FIELD_USERNAME");
    if (hasWord("city")) fields.push("FIELD_CITY");
    if (hasWord("zip") || hasWord("postal")) fields.push("FIELD_ZIP");
    if (hasWord("company") || hasWord("organization")) fields.push("FIELD_COMPANY");

    if (fields.length === 0) {
      fields.push("FIELD_NAME", "FIELD_EMAIL");
    }

    return {
      tokens: ["CONTACT_FORM", ...fields],
      source: "natural_language",
    };
  }

  // ANIMATION
  if (hasWord("animation") || hasWord("animate") || hasWord("effect")) {
    let anim = "ANIM_FADE_IN";

    if (hasWord("fade") && hasWord("out")) anim = "ANIM_FADE_OUT";
    else if (hasWord("fade")) anim = "ANIM_FADE_IN";
    else if (hasPhrase("slide left") || hasWord("slideleft")) anim = "ANIM_SLIDE_LEFT";
    else if (hasPhrase("slide right") || hasWord("slideright")) anim = "ANIM_SLIDE_RIGHT";
    else if (hasPhrase("slide up") || hasWord("slideup")) anim = "ANIM_SLIDE_UP";
    else if (hasPhrase("slide down") || hasWord("slidedown")) anim = "ANIM_SLIDE_DOWN";
    else if (hasWord("grow") || hasWord("expand")) anim = "ANIM_GROW";
    else if (hasWord("shrink")) anim = "ANIM_SHRINK";
    else if (hasWord("bounce")) anim = "ANIM_BOUNCE";
    else if (hasWord("spin") || hasWord("spinner") || hasWord("loading")) anim = "ANIM_SPIN";
    else if (hasWord("pulse")) anim = "ANIM_PULSE";
    else if (hasWord("shake")) anim = "ANIM_SHAKE";
    else if (hasWord("flip")) anim = "ANIM_FLIP";
    else if (hasWord("rotate")) anim = "ANIM_ROTATE";

    let duration = "DURATION_SHORT";
    if (hasWord("instant")) duration = "DURATION_INSTANT";
    else if (hasWord("short")) duration = "DURATION_SHORT";
    else if (hasWord("medium") || hasWord("normal")) duration = "DURATION_MEDIUM";
    else if (hasWord("long") || hasWord("slow")) duration = "DURATION_LONG";

    let ease = "EASE_IN_OUT";
    if (hasWord("linear")) ease = "EASE_LINEAR";
    else if (hasPhrase("ease in")) ease = "EASE_IN";
    else if (hasPhrase("ease out")) ease = "EASE_OUT";
    else if (hasPhrase("ease in out") || hasPhrase("ease-in-out")) ease = "EASE_IN_OUT";

    return {
      tokens: ["ANIMATION", anim, duration, ease],
      source: "natural_language",
    };
  }

  // BADGE
  if (hasWord("badge") || hasWord("tag") || hasWord("label")) {
    const color = getColor() ?? "COLOR_BLUE";
    let text = "TEXT_INFO";

    if (hasWord("new")) text = "TEXT_NEW";
    else if (hasWord("success") || hasWord("ok") || hasWord("done")) text = "TEXT_SUCCESS";
    else if (hasWord("error") || hasWord("failed")) text = "TEXT_ERROR";
    else if (hasWord("warning") || hasWord("caution")) text = "TEXT_WARNING";
    else if (hasWord("info")) text = "TEXT_INFO";

    return {
      tokens: ["BADGE", color, text],
      source: "natural_language",
    };
  }

  // OVOID_HEAD / AVATAR
  if (hasWord("head") || hasWord("face") || hasWord("avatar")) {
    const color = getColor() ?? "COLOR_SKIN";
    let shade = "SHADE_SOFT";
    if (hasWord("warm")) shade = "SHADE_WARM";
    else if (hasWord("cool")) shade = "SHADE_COOL";
    else if (hasWord("soft")) shade = "SHADE_SOFT";

    return {
      tokens: ["OVOID_HEAD", color, shade],
      source: "natural_language",
    };
  }

  // CARD
  if (hasWord("card")) {
    const color = getColor() ?? "COLOR_WHITE";
    let layout = "LAYOUT_STACK";
    if (hasWord("row")) layout = "LAYOUT_ROW";
    else if (hasWord("grid")) layout = "LAYOUT_GRID";

    let shadow = "SHADOW_SMALL";
    if (hasWord("no") && hasWord("shadow")) shadow = "SHADOW_NONE";
    else if (hasWord("medium")) shadow = "SHADOW_MEDIUM";
    else if (hasWord("large")) shadow = "SHADOW_LARGE";

    let rounded = "ROUNDED_MEDIUM";
    if (hasWord("small") && hasWord("rounded")) rounded = "ROUNDED_SMALL";
    else if (hasWord("large") && hasWord("rounded")) rounded = "ROUNDED_LARGE";

    return {
      tokens: ["CARD", color, layout, shadow, rounded],
      source: "natural_language",
    };
  }

  // Default: no recognized component
  return { tokens: null, source: "natural_language" };
}

// ---------- Single-component renderer ----------

function renderSingleComponent(tokens: string[]): string | null {
  // BUTTON
  if (
    tokens[0] === "COMPONENT_START" &&
    tokens[1] === "BUTTON"
  ) {
    const color = tokens[2] ?? "COLOR_BLUE";
    const textToken = tokens[3] ?? "TEXT_SAVE";

    const colorMap: Record<string, string> = {
      COLOR_RED: "#dc2626",
      COLOR_GREEN: "#16a34a",
      COLOR_BLUE: "#2563eb",
      COLOR_YELLOW: "#ca8a04",
      COLOR_PURPLE: "#9333ea",
      COLOR_PINK: "#db2777",
      COLOR_ORANGE: "#ea580c",
      COLOR_TEAL: "#0d9488",
      COLOR_GRAY: "#4b5563",
      COLOR_BLACK: "#111827",
      COLOR_WHITE: "#ffffff",
    };

    const bg = colorMap[color] ?? "#2563eb";
    const textColor =
      color === "COLOR_YELLOW" || color === "COLOR_WHITE" ? "#111827" : "#ffffff";

    const labelText =
      textToken === "TEXT_SAVE"
        ? "save"
        : textToken === "TEXT_DELETE"
        ? "delete"
        : textToken === "TEXT_SUBMIT"
        ? "submit"
        : textToken === "TEXT_CANCEL"
        ? "cancel"
        : "action";

    return `<button type="button" style="padding:10px 16px;border:0;border-radius:8px;background:${bg};color:${textColor};font-weight:700;cursor:pointer;">${labelText}</button>`;
  }

  // ALERT
  if (
    tokens[0] === "COMPONENT_START" &&
    tokens[1] === "ALERT"
  ) {
    const color = tokens[2] ?? "COLOR_YELLOW";
    const textToken = tokens[3] ?? "TEXT_WARNING";

    const colorStyles: Record<
      string,
      { bg: string; border: string; text: string; title: string }
    > = {
      COLOR_RED: {
        bg: "#fee2e2",
        border: "#ef4444",
        text: "#7f1d1d",
        title: "Error",
      },
      COLOR_GREEN: {
        bg: "#dcfce7",
        border: "#22c55e",
        text: "#14532d",
        title: "Success",
      },
      COLOR_BLUE: {
        bg: "#dbeafe",
        border: "#3b82f6",
        text: "#1e3a8a",
        title: "Info",
      },
      COLOR_YELLOW: {
        bg: "#fef9c3",
        border: "#facc15",
        text: "#713f12",
        title: "Warning",
      },
      COLOR_PURPLE: {
        bg: "#f3e8ff",
        border: "#a855f7",
        text: "#581c87",
        title: "Notice",
      },
      COLOR_PINK: {
        bg: "#fce7f3",
        border: "#ec4899",
        text: "#831843",
        title: "Heads up",
      },
      COLOR_ORANGE: {
        bg: "#ffedd5",
        border: "#f97316",
        text: "#7c2d12",
        title: "Attention",
      },
      COLOR_TEAL: {
        bg: "#ccfbf1",
        border: "#14b8a6",
        text: "#134e4a",
        title: "Tip",
      },
      COLOR_GRAY: {
        bg: "#f3f4f6",
        border: "#6b7280",
        text: "#1f2937",
        title: "Note",
      },
      COLOR_BLACK: {
        bg: "#111827",
        border: "#000000",
        text: "#f9fafb",
        title: "Alert",
      },
      COLOR_WHITE: {
        bg: "#ffffff",
        border: "#d1d5db",
        text: "#111827",
        title: "Alert",
      },
    };

    const style = colorStyles[color] ?? colorStyles.COLOR_YELLOW;

    const titleText =
      textToken === "TEXT_WARNING"
        ? "Warning"
        : textToken === "TEXT_SUCCESS"
        ? "Success"
        : textToken === "TEXT_DANGER"
        ? "Danger"
        : textToken === "TEXT_INFO"
        ? "Info"
        : style.title;

    return `<div role="alert" style="padding:12px 14px;border:1px solid ${style.border};border-radius:8px;background:${style.bg};color:${style.text};font-family:system-ui;">
      <strong>${titleText}:</strong> Please review the information before continuing.
    </div>`;
  }

  // CONTACT_FORM
  if (
    tokens[0] === "COMPONENT_START" &&
    tokens[1] === "CONTACT_FORM"
  ) {
    const fields: string[] = [];
    for (let i = 2; i < tokens.length; i++) {
      if (tokens[i].startsWith("FIELD_")) {
        fields.push(tokens[i]);
      }
    }

    const fieldLabels: Record<
      string,
      { label: string; type: string; placeholder: string }
    > = {
      FIELD_NAME: { label: "Name", type: "text", placeholder: "Your name" },
      FIELD_EMAIL: {
        label: "Email",
        type: "email",
        placeholder: "you@example.com",
      },
      FIELD_PASSWORD: {
        label: "Password",
        type: "password",
        placeholder: "Password",
      },
      FIELD_PHONE: {
        label: "Phone",
        type: "tel",
        placeholder: "+1 (555) 000‑0000",
      },
      FIELD_ADDRESS: {
        label: "Address",
        type: "text",
        placeholder: "123 Main St",
      },
      FIELD_CITY: {
        label: "City",
        type: "text",
        placeholder: "San Francisco",
      },
      FIELD_ZIP: {
        label: "ZIP / Postal code",
        type: "text",
        placeholder: "94107",
      },
      FIELD_COUNTRY: {
        label: "Country",
        type: "text",
        placeholder: "United States",
      },
      FIELD_MESSAGE: {
        label: "Message",
        type: "text",
        placeholder: "How can we help?",
      },
      FIELD_COMPANY: {
        label: "Company",
        type: "text",
        placeholder: "Acme Inc.",
      },
      FIELD_TITLE: {
        label: "Job title",
        type: "text",
        placeholder: "Product Manager",
      },
      FIELD_WEBSITE: {
        label: "Website",
        type: "url",
        placeholder: "https://example.com",
      },
      FIELD_BIO: {
        label: "Bio",
        type: "text",
        placeholder: "Tell us about yourself",
      },
    };

    const inputsHtml = fields
      .map((f) => {
        const spec = fieldLabels[f] ?? { label: f, type: "text", placeholder: f };
        const id = `rnn-${f.toLowerCase()}`;
        return `<label for="${id}" style="display:block;margin-bottom:6px;color:#374151;">${spec.label}</label>
<input id="${id}" name="${f.toLowerCase()}" type="${spec.type}" placeholder="${spec.placeholder}" style="box-sizing:border-box;width:100%;padding:10px;border:1px solid #d1d5db;border-radius:8px;">`;
      })
      .join("\n");

    return `<form style="display:grid;gap:12px;max-width:380px;padding:18px;border:1px solid #d1d5db;border-radius:12px;font-family:system-ui;">
${inputsHtml}
<button type="submit" style="margin-top:6px;padding:10px 16px;border:0;border-radius:8px;background:#16a34a;color:#fff;font-weight:700;cursor:pointer;">Submit</button>
</form>`;
  }

  // ANIMATION
  if (
    tokens[0] === "COMPONENT_START" &&
    tokens[1] === "ANIMATION"
  ) {
    const anim = tokens[2] ?? "ANIM_FADE_IN";
    const duration = tokens[3] ?? "DURATION_SHORT";
    const ease = tokens[4] ?? "EASE_IN_OUT";

    const durationMap: Record<string, string> = {
      DURATION_INSTANT: "0ms",
      DURATION_SHORT: "500ms",
      DURATION_MEDIUM: "900ms",
      DURATION_LONG: "1500ms",
    };

    const easeMap: Record<string, string> = {
      EASE_LINEAR: "linear",
      EASE_IN: "ease-in",
      EASE_OUT: "ease-out",
      EASE_IN_OUT: "ease-in-out",
    };

    const dur = durationMap[duration] ?? "700ms";
    const eas = easeMap[ease] ?? "ease-in-out";

    let keyframes = `
      from { opacity: 0; transform: translateY(12px); }
      to { opacity: 1; transform: translateY(0); }
    `;
    let name = "oshpytFadeIn";

    switch (anim) {
      case "ANIM_FADE_OUT":
        keyframes = `
          from { opacity: 1; }
          to { opacity: 0; }
        `;
        name = "oshpytFadeOut";
        break;
      case "ANIM_SLIDE_LEFT":
        keyframes = `
          from { opacity: 0; transform: translateX(20px); }
          to { opacity: 1; transform: translateX(0); }
        `;
        name = "oshpytSlideLeft";
        break;
      case "ANIM_SLIDE_RIGHT":
        keyframes = `
          from { opacity: 0; transform: translateX(-20px); }
          to { opacity: 1; transform: translateX(0); }
        `;
        name = "oshpytSlideRight";
        break;
      case "ANIM_SLIDE_UP":
        keyframes = `
          from { opacity: 0; transform: translateY(20px); }
          to { opacity: 1; transform: translateY(0); }
        `;
        name = "oshpytSlideUp";
        break;
      case "ANIM_SLIDE_DOWN":
        keyframes = `
          from { opacity: 0; transform: translateY(-20px); }
          to { opacity: 1; transform: translateY(0); }
        `;
        name = "oshpytSlideDown";
        break;
      case "ANIM_GROW":
        keyframes = `
          from { opacity: 0; transform: scale(0.9); }
          to { opacity: 1; transform: scale(1); }
        `;
        name = "oshpytGrow";
        break;
      case "ANIM_SHRINK":
        keyframes = `
          from { opacity: 1; transform: scale(1.05); }
          to { opacity: 1; transform: scale(1); }
        `;
        name = "oshpytShrink";
        break;
      case "ANIM_BOUNCE":
        keyframes = `
          0% { opacity: 0; transform: translateY(-10px); }
          50% { opacity: 1; transform: translateY(4px); }
          100% { opacity: 1; transform: translateY(0); }
        `;
        name = "oshpytBounce";
        break;
      case "ANIM_SPIN":
        keyframes = `
          from { transform: rotate(0deg); }
          to { transform: rotate(360deg); }
        `;
        name = "oshpytSpin";
        break;
      case "ANIM_PULSE":
        keyframes = `
          0%, 100% { opacity: 1; transform: scale(1); }
          50% { opacity: 0.8; transform: scale(0.98); }
        `;
        name = "oshpytPulse";
        break;
      case "ANIM_SHAKE":
        keyframes = `
          0%, 100% { transform: translateX(0); }
          25% { transform: translateX(-4px); }
          75% { transform: translateX(4px); }
        `;
        name = "oshpytShake";
        break;
      case "ANIM_FLIP":
        keyframes = `
          from { transform: rotateY(-90deg); opacity: 0; }
          to { transform: rotateY(0deg); opacity: 1; }
        `;
        name = "oshpytFlip";
        break;
      case "ANIM_ROTATE":
        keyframes = `
          from { transform: rotate(0deg); }
          to { transform: rotate(360deg); }
        `;
        name = "oshpytRotate";
        break;
    }

    return `<div style="padding:22px;border-radius:12px;background:#eff6ff;color:#1e3a8a;font:600 18px system-ui;animation:${name} ${dur} ${eas} both;">
      Animation preview (${anim.replace("ANIM_", "")})
    </div>
    <style>
      @keyframes ${name} { ${keyframes} }
    </style>`;
  }

  // BADGE
  if (
    tokens[0] === "COMPONENT_START" &&
    tokens[1] === "BADGE"
  ) {
    const color = tokens[2] ?? "COLOR_BLUE";
    const textToken = tokens[3] ?? "TEXT_INFO";

    const colorMap: Record<
      string,
      { bg: string; text: string; border?: string }
    > = {
      COLOR_RED: { bg: "#fee2e2", text: "#b91c1c" },
      COLOR_GREEN: { bg: "#dcfce7", text: "#15803d" },
      COLOR_BLUE: { bg: "#dbeafe", text: "#1d4ed8" },
      COLOR_YELLOW: { bg: "#fef3c7", text: "#a16207" },
      COLOR_PURPLE: { bg: "#f3e8ff", text: "#6b21a8" },
      COLOR_PINK: { bg: "#fce7f3", text: "#9d174d" },
      COLOR_ORANGE: { bg: "#ffedd5", text: "#9a3412" },
      COLOR_TEAL: { bg: "#ccfbf1", text: "#0f766e" },
      COLOR_GRAY: { bg: "#f3f4f6", text: "#374151" },
      COLOR_BLACK: { bg: "#111827", text: "#f9fafb" },
      COLOR_WHITE: { bg: "#ffffff", text: "#111827", border: "#d1d5db" },
    };

    const c = colorMap[color] ?? colorMap.COLOR_BLUE;
    const border = c.border ? `border:1px solid ${c.border};` : "";

    const label =
      textToken === "TEXT_NEW"
        ? "New"
        : textToken === "TEXT_SUCCESS"
        ? "Success"
        : textToken === "TEXT_ERROR"
        ? "Error"
        : textToken === "TEXT_WARNING"
        ? "Warning"
        : textToken === "TEXT_INFO"
        ? "Info"
        : "Badge";

    return `<span style="display:inline-block;padding:4px 10px;border-radius:999px;background:${c.bg};color:${c.text};${border}font:700 12px/1 Arial,sans-serif;">${label}</span>`;
  }

  // OVOID_HEAD
  if (
    tokens[0] === "COMPONENT_START" &&
    tokens[1] === "OVOID_HEAD"
  ) {
    const color = tokens[2] ?? "COLOR_SKIN";
    const shade = tokens[3] ?? "SHADE_SOFT";

    const colorMap: Record<string, string> = {
      COLOR_SKIN: "#fcd9b2",
      COLOR_RED: "#fca5a5",
      COLOR_GREEN: "#86efac",
      COLOR_BLUE: "#93c5fd",
      COLOR_YELLOW: "#fde68a",
      COLOR_PURPLE: "#d8b4fe",
      COLOR_PINK: "#f9a8d4",
      COLOR_ORANGE: "#fdba74",
      COLOR_TEAL: "#99f6e4",
      COLOR_GRAY: "#d1d5db",
      COLOR_BLACK: "#6b7280",
      COLOR_WHITE: "#f9fafb",
    };

    const shadeMap: Record<string, number> = {
      SHADE_SOFT: 0.9,
      SHADE_WARM: 1.0,
      SHADE_COOL: 1.1,
    };

    const base = colorMap[color] ?? "#fcd9b2";
    const mult = shadeMap[shade] ?? 1.0;

    return `<div aria-label="ovoid head" style="width:90px;height:110px;border-radius:60px 60px 70px 70px;background:${base};box-shadow:inset 0 -10px 20px rgba(0,0,0,${mult * 0.15});margin:10px auto;"></div>`;
  }

  // CARD
  if (
    tokens[0] === "COMPONENT_START" &&
    tokens[1] === "CARD"
  ) {
    const color = tokens[2] ?? "COLOR_WHITE";
    const layout = tokens[3] ?? "LAYOUT_STACK";
    const shadow = tokens[4] ?? "SHADOW_SMALL";
    const rounded = tokens[5] ?? "ROUNDED_MEDIUM";

    const colorMap: Record<string, string> = {
      COLOR_RED: "#fef2f2",
      COLOR_GREEN: "#f0fdf4",
      COLOR_BLUE: "#eff6ff",
      COLOR_YELLOW: "#fefce8",
      COLOR_PURPLE: "#faf5ff",
      COLOR_PINK: "#fdf2f8",
      COLOR_ORANGE: "#fff7ed",
      COLOR_TEAL: "#f0fdfa",
      COLOR_GRAY: "#f9fafb",
      COLOR_BLACK: "#111827",
      COLOR_WHITE: "#ffffff",
    };

    const shadowMap: Record<string, string> = {
      SHADOW_NONE: "none",
      SHADOW_SMALL:
        "0 1px 3px rgba(0,0,0,0.1), 0 1px 2px rgba(0,0,0,0.06)",
      SHADOW_MEDIUM:
        "0 4px 6px -1px rgba(0,0,0,0.1), 0 2px 4px -1px rgba(0,0,0,0.06)",
      SHADOW_LARGE:
        "0 10px 15px -3px rgba(0,0,0,0.1), 0 4px 6px -2px rgba(0,0,0,0.05)",
    };

    const roundedMap: Record<string, string> = {
      ROUNDED_SMALL: "8px",
      ROUNDED_MEDIUM: "12px",
      ROUNDED_LARGE: "20px",
    };

    const bg = colorMap[color] ?? "#ffffff";
    const box = shadowMap[shadow] ?? shadowMap.SHADOW_SMALL;
    const rad = roundedMap[rounded] ?? "12px";

    let gap = "12px";
    let flexDir = "column";
    if (layout === "LAYOUT_ROW") flexDir = "row";
    if (layout === "LAYOUT_GRID") gap = "16px";

    return `<div style="display:flex;flex-direction:${flexDir};gap:${gap};padding:18px;background:${bg};border-radius:${rad};box-shadow:${box};font-family:system-ui;">
      <div style="font-weight:700;">Card title</div>
      <div style="opacity:0.8;">Card content goes here.</div>
    </div>`;
  }

  return null;
}

// ---------- Multi-component plan renderer ----------

function renderTokens(tokens: string[]): string | null {
  const parts: string[] = [];

  let i = 0;
  while (i < tokens.length) {
    // Skip until a recognized start
    if (tokens[i] !== "COMPONENT_START" && !isComponentType(tokens[i])) {
      i++;
      continue;
    }

    let componentType: string;

    if (tokens[i] === "COMPONENT_START") {
      i++; // move past COMPONENT_START
      if (i >= tokens.length) break;
      componentType = tokens[i];
      i++;
    } else {
      componentType = tokens[i];
      i++;
    }

    const componentTokens = ["COMPONENT_START", componentType];

    // Consume tokens until we see the start of another component or COMPONENT_END
    while (i < tokens.length) {
      const t = tokens[i];

      if (t === "COMPONENT_END") {
        i++;
        break;
      }

      if (t === "COMPONENT_START" || isComponentType(t)) {
        // Start of next component; stop this one here
        break;
      }

      componentTokens.push(t);
      i++;
    }

    const html = renderSingleComponent(componentTokens);
    if (html) {
      parts.push(html);
    }
  }

  if (parts.length === 0) {
    return null;
  }

  return `<div style="display:grid;gap:16px;max-width:480px;padding:18px;border:1px solid #e5e7eb;border-radius:12px;font-family:system-ui;">
${parts.join("\n")}
</div>`;
}

function isComponentType(token: string): boolean {
  return [
    "BUTTON",
    "ALERT",
    "CONTACT_FORM",
    "ANIMATION",
    "BADGE",
    "OVOID_HEAD",
    "CARD",
  ].includes(token);
}

// ---------- RNN helpers ----------

function advanceHidden(
  tokenId: number,
  hidden: Tensor,
  meta: RnnMeta,
  Wx: Tensor,
  Wh: Tensor
): Tensor {
  const input = makeRow(oneHot(tokenId, meta.vocabularySize));
  const inputPart = Tensor.allocate(1, meta.hiddenSize);
  const memoryPart = Tensor.allocate(1, meta.hiddenSize);

  try {
    input.matmulTo(Wx, inputPart);
    hidden.matmulTo(Wh, memoryPart);

    const inputValues = inputPart.download();
    const memoryValues = memoryPart.download();
    const nextValues = new Float32Array(meta.hiddenSize);

    for (let i = 0; i < meta.hiddenSize; i++) {
      const sum = inputValues[i] + memoryValues[i];

      nextValues[i] = sum >= 0 ? sum : sum * meta.negativeSlope;
    }

    return makeRow(nextValues);
  } finally {
    input.destroy();
    inputPart.destroy();
    memoryPart.destroy();
  }
}

function generateTokens(
  promptTokens: string[],
  meta: RnnMeta,
  vocabulary: Map<string, number>,
  Wx: Tensor,
  Wh: Tensor,
  Wo: Tensor
): string[] {
  const startToken = "COMPONENT_START";
  const endToken = "COMPONENT_END";
  const startId = vocabulary.get(startToken);
  const endId = vocabulary.get(endToken);

  if (startId == null || endId == null) {
    throw new Error(
      "Checkpoint vocabulary requires COMPONENT_START and COMPONENT_END."
    );
  }

  const cleanPrompt = promptTokens.filter(
    (token) => token !== startToken && token !== endToken
  );

  const seedTokens = [startToken, ...cleanPrompt];
  const generatedTokens = [...seedTokens];
  let hidden = makeRow(zeros(meta.hiddenSize));

  try {
    for (let i = 0; i < seedTokens.length - 1; i++) {
      const tokenId = vocabulary.get(seedTokens[i]);

      if (tokenId == null) {
        throw new Error(`Unknown seed token: ${seedTokens[i]}`);
      }

      const nextHidden = advanceHidden(tokenId, hidden, meta, Wx, Wh);
      hidden.destroy();
      hidden = nextHidden;
    }

    let currentToken = seedTokens[seedTokens.length - 1];

    for (let step = 0; step < meta.maxGenerationTokens; step++) {
      const tokenId = vocabulary.get(currentToken);

      if (tokenId == null) {
        throw new Error(`Unknown current token: ${currentToken}`);
      }

      const nextHidden = advanceHidden(tokenId, hidden, meta, Wx, Wh);
      const output = Tensor.allocate(1, meta.vocabularySize);

      try {
        nextHidden.matmulTo(Wo, output);
        output.softmax();

        const nextId = argmax(output.download(), new Set([startId]));
        const nextToken = meta.vocabulary[nextId];

        generatedTokens.push(nextToken);

        hidden.destroy();
        hidden = nextHidden;
        currentToken = nextToken;

        if (nextId === endId) {
          break;
        }
      } finally {
        output.destroy();
      }
    }

    return generatedTokens;
  } finally {
    hidden.destroy();
  }
}

// ---------- Server ----------

function main(): void {
  const meta = loadMeta();

  const vocabulary = new Map<string, number>(
    meta.vocabulary.map((token, index) => [token, index])
  );

  const Wx = Tensor.fromArray(
    loadFloat32(
      `${MODEL_DIR}/rnn_Wx.bin`,
      meta.vocabularySize * meta.hiddenSize
    ),
    meta.vocabularySize,
    meta.hiddenSize
  );

  const Wh = Tensor.fromArray(
    loadFloat32(
      `${MODEL_DIR}/rnn_Wh.bin`,
      meta.hiddenSize * meta.hiddenSize
    ),
    meta.hiddenSize,
    meta.hiddenSize
  );

  const Wo = Tensor.fromArray(
    loadFloat32(
      `${MODEL_DIR}/rnn_Wo.bin`,
      meta.hiddenSize * meta.vocabularySize
    ),
    meta.hiddenSize,
    meta.vocabularySize
  );

  const app = express();

  app.use(
    helmet({
      contentSecurityPolicy: false,
    })
  );

  app.use(express.json({ limit: "32kb" }));
  app.use(express.urlencoded({ extended: false, limit: "8kb" }));

  app.use(express.static(RNN_DEV_DIR));

  app.get("/health", (_request, response) => {
    response.json({
      ok: true,
      model: meta.architecture,
      vocabularySize: meta.vocabularySize,
      hiddenSize: meta.hiddenSize,
    });
  });

  app.post("/chat", (request, response) => {
    const body = request.body as ChatRequest;

    if (typeof body.text !== "string" || !body.text.trim()) {
      return response.status(400).json({
        error: "Provide at least one supported prompt token.",
      });
    }

    try {
      const text = body.text.trim();
      console.log("OSHPYT /chat received:", text);

      const normalizedIntent = normalizeUserIntent(text);

      if (!normalizedIntent.tokens) {
        return response.status(422).json({
          error: "Prompt does not describe a supported component.",
        });
      }

      const seedTokens = normalizedIntent.tokens;

      const generatedTokens = generateTokens(
        seedTokens,
        meta,
        vocabulary,
        Wx,
        Wh,
        Wo
      );

      console.log(`RNN response: ${generatedTokens.join(" -> ")}`);

      const reply = renderTokens(generatedTokens);

      if (reply == null) {
        return response.status(500).json({
          error: "Generated token plan has no render template.",
        });
      }

      return response.status(200).json({
        reply,
        tokens: generatedTokens,
        mode: "rnn_generated_natural_language",
        stoppedAt: generatedTokens[generatedTokens.length - 1],
        promptTokens: seedTokens,
      });
    } catch (error) {
      const message =
        error instanceof Error ? error.message : "Unknown RNN server error.";

      console.error("RNN error:", message);

      return response.status(500).json({ error: message });
    }
  });

  const server = app.listen(PORT, () => {
    console.log("OSHPYT RNN server active.");
    console.log(`RNN API listening on http://localhost:${PORT}`);
    console.log(
      `Loaded ${meta.architecture}; vocabulary ${meta.vocabularySize}; hidden width ${meta.hiddenSize}.`
    );
  });

  function shutdown(): void {
    console.log("\nOSHPYT RNN server shutting down.");

    server.close(() => {
      Wx.destroy();
      Wh.destroy();
      Wo.destroy();
      process.exit(0);
    });
  }

  process.on("SIGINT", shutdown);
  process.on("SIGTERM", shutdown);
}

main();