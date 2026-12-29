export type ButtonColor = "blue" | "green" | "red" | "yellow";
export type ButtonLabel = "save" | "submit" | "delete" | "cancel";

export type UiSpec =
  | {
      kind: "button";
      color: ButtonColor;
      label: ButtonLabel;
    }
  | {
      kind: "alert";
      tone: "warning" | "success" | "danger";
    }
  | {
      kind: "contactForm";
      fields: Array<"name" | "email" | "password">;
    };

export const MAX_PLAN_TOKENS = 24;

export const ALL_TOKENS = [
  "COMPONENT_START",
  "COMPONENT_END",

  "BUTTON",
  "COLOR_BLUE",
  "COLOR_GREEN",
  "COLOR_RED",
  "COLOR_YELLOW",
  "TEXT_SAVE",
  "TEXT_SUBMIT",
  "TEXT_DELETE",
  "TEXT_CANCEL",

  "ALERT",
  "TEXT_WARNING",
  "TEXT_SUCCESS",
  "TEXT_DANGER",

  "CONTACT_FORM",
  "FIELD_NAME",
  "FIELD_EMAIL",
  "FIELD_PASSWORD",
  "BUTTON_SUBMIT",
] as const;

export type UiToken = (typeof ALL_TOKENS)[number];

const allowedNext: Partial<Record<UiToken, UiToken[]>> = {
  COMPONENT_START: ["BUTTON", "ALERT", "CONTACT_FORM"],

  BUTTON: [
    "COLOR_BLUE",
    "COLOR_GREEN",
    "COLOR_RED",
    "COLOR_YELLOW",
  ],

  COLOR_BLUE: ["TEXT_SAVE", "TEXT_SUBMIT"],
  COLOR_GREEN: ["TEXT_SAVE", "TEXT_SUBMIT"],
  COLOR_RED: ["TEXT_DELETE"],
  COLOR_YELLOW: ["TEXT_CANCEL"],

  TEXT_SAVE: ["COMPONENT_END"],
  TEXT_SUBMIT: ["COMPONENT_END"],
  TEXT_DELETE: ["COMPONENT_END"],
  TEXT_CANCEL: ["COMPONENT_END"],

  ALERT: ["COLOR_YELLOW", "COLOR_GREEN", "COLOR_RED"],
  TEXT_WARNING: ["COMPONENT_END"],
  TEXT_SUCCESS: ["COMPONENT_END"],
  TEXT_DANGER: ["COMPONENT_END"],

  CONTACT_FORM: ["FIELD_NAME", "FIELD_EMAIL", "FIELD_PASSWORD"],
  FIELD_NAME: ["FIELD_EMAIL", "FIELD_PASSWORD", "BUTTON_SUBMIT"],
  FIELD_EMAIL: ["FIELD_PASSWORD", "BUTTON_SUBMIT"],
  FIELD_PASSWORD: ["BUTTON_SUBMIT"],
  BUTTON_SUBMIT: ["COMPONENT_END"],
};

export function getAllowedNext(token: UiToken): UiToken[] {
  return allowedNext[token] ?? ["COMPONENT_END"];
}

function toToken(value: string): UiToken | null {
  return ALL_TOKENS.includes(value as UiToken)
    ? (value as UiToken)
    : null;
}

function contains(text: string, value: string): boolean {
  return text.includes(value);
}

/*
  This is the temporary deterministic "model score" layer.

  Replace chooseGreedyToken() later with your RNN's output logits:
  1. Run the RNN for the previous token and hidden state.
  2. Mask every token not in `allowed`.
  3. Choose the highest remaining logit.

  The grammar, parser, and renderer remain unchanged.
*/
function scoreToken(
  token: UiToken,
  prompt: string,
  previous: UiToken,
): number {
  let score = 0;

  if (token === "BUTTON" && contains(prompt, "button")) score += 100;
  if (token === "ALERT" && contains(prompt, "alert")) score += 100;
  if (token === "CONTACT_FORM" && contains(prompt, "form")) score += 100;

  if (token === "COLOR_BLUE" && contains(prompt, "blue")) score += 100;
  if (token === "COLOR_GREEN" && contains(prompt, "green")) score += 100;
  if (token === "COLOR_RED" && contains(prompt, "red")) score += 100;
  if (token === "COLOR_YELLOW" && contains(prompt, "yellow")) score += 100;

  if (token === "TEXT_SAVE" && contains(prompt, "save")) score += 100;
  if (token === "TEXT_SUBMIT" && contains(prompt, "submit")) score += 100;
  if (token === "TEXT_DELETE" && contains(prompt, "delete")) score += 100;
  if (token === "TEXT_CANCEL" && contains(prompt, "cancel")) score += 100;

  if (token === "TEXT_WARNING" && contains(prompt, "warning")) score += 100;
  if (token === "TEXT_SUCCESS" && contains(prompt, "success")) score += 100;
  if (token === "TEXT_DANGER" && contains(prompt, "danger")) score += 100;

  if (token === "FIELD_NAME" && contains(prompt, "name")) score += 100;
  if (token === "FIELD_EMAIL" && contains(prompt, "email")) score += 100;
  if (token === "FIELD_PASSWORD" && contains(prompt, "password")) score += 100;

  if (
    previous === "ALERT" &&
    token === "COLOR_YELLOW" &&
    contains(prompt, "warning")
  ) {
    score += 100;
  }

  if (
    previous === "ALERT" &&
    token === "COLOR_GREEN" &&
    contains(prompt, "success")
  ) {
    score += 100;
  }

  if (
    previous === "ALERT" &&
    token === "COLOR_RED" &&
    contains(prompt, "danger")
  ) {
    score += 100;
  }

  if (
    previous === "COLOR_YELLOW" &&
    token === "TEXT_WARNING" &&
    contains(prompt, "warning")
  ) {
    score += 100;
  }

  if (
    previous === "COLOR_GREEN" &&
    token === "TEXT_SUCCESS" &&
    contains(prompt, "success")
  ) {
    score += 100;
  }

  if (
    previous === "COLOR_RED" &&
    token === "TEXT_DANGER" &&
    contains(prompt, "danger")
  ) {
    score += 100;
  }

  if (
    previous === "CONTACT_FORM" &&
    token === "FIELD_NAME"
  ) {
    score += 10;
  }

  if (
    previous === "FIELD_NAME" &&
    token === "FIELD_EMAIL"
  ) {
    score += 10;
  }

  if (
    previous === "FIELD_EMAIL" &&
    token === "FIELD_PASSWORD" &&
    contains(prompt, "password")
  ) {
    score += 100;
  }

  if (
    previous === "FIELD_EMAIL" &&
    token === "BUTTON_SUBMIT" &&
    !contains(prompt, "password")
  ) {
    score += 100;
  }

  if (
    previous === "FIELD_PASSWORD" &&
    token === "BUTTON_SUBMIT"
  ) {
    score += 100;
  }

  return score;
}

function chooseGreedyToken(
  allowed: UiToken[],
  prompt: string,
  previous: UiToken,
): UiToken {
  let best = allowed[0];
  let bestScore = Number.NEGATIVE_INFINITY;

  for (const candidate of allowed) {
    const candidateScore = scoreToken(candidate, prompt, previous);

    if (candidateScore > bestScore) {
      best = candidate;
      bestScore = candidateScore;
    }
  }

  return best;
}

export function generateConstrainedPlan(prompt: string): UiToken[] {
  const normalized = prompt.toLowerCase().trim();
  const tokens: UiToken[] = ["COMPONENT_START"];

  let previous: UiToken = "COMPONENT_START";

  for (let step = 0; step < MAX_PLAN_TOKENS; step += 1) {
    const allowed = getAllowedNext(previous);
    const next = chooseGreedyToken(allowed, normalized, previous);

    tokens.push(next);

    if (next === "COMPONENT_END") {
      return tokens;
    }

    previous = next;
  }

  return [...tokens, "COMPONENT_END"];
}

export function parseUiSpec(tokens: string[]): UiSpec | null {
  const tokenSet = new Set(tokens);

  if (
    tokens[0] !== "COMPONENT_START" ||
    tokens[tokens.length - 1] !== "COMPONENT_END"
  ) {
    return null;
  }

  if (tokens[1] === "BUTTON") {
    const colorToken = tokens[2];
    const textToken = tokens[3];

    const colors: Record<string, ButtonColor> = {
      COLOR_BLUE: "blue",
      COLOR_GREEN: "green",
      COLOR_RED: "red",
      COLOR_YELLOW: "yellow",
    };

    const labels: Record<string, ButtonLabel> = {
      TEXT_SAVE: "save",
      TEXT_SUBMIT: "submit",
      TEXT_DELETE: "delete",
      TEXT_CANCEL: "cancel",
    };

    const color = colors[colorToken];
    const label = labels[textToken];

    if (!color || !label || tokens.length !== 5) {
      return null;
    }

    return { kind: "button", color, label };
  }

  if (tokens[1] === "ALERT") {
    const color = tokens[2];
    const text = tokens[3];

    if (
      color === "COLOR_YELLOW" &&
      text === "TEXT_WARNING" &&
      tokens.length === 5
    ) {
      return { kind: "alert", tone: "warning" };
    }

    if (
      color === "COLOR_GREEN" &&
      text === "TEXT_SUCCESS" &&
      tokens.length === 5
    ) {
      return { kind: "alert", tone: "success" };
    }

    if (
      color === "COLOR_RED" &&
      text === "TEXT_DANGER" &&
      tokens.length === 5
    ) {
      return { kind: "alert", tone: "danger" };
    }

    return null;
  }

  if (tokens[1] === "CONTACT_FORM") {
    const fields: Array<"name" | "email" | "password"> = [];

    for (const token of tokens.slice(2, -2)) {
      if (token === "FIELD_NAME") fields.push("name");
      if (token === "FIELD_EMAIL") fields.push("email");
      if (token === "FIELD_PASSWORD") fields.push("password");
    }

    const endsWithSubmit =
      tokens[tokens.length - 2] === "BUTTON_SUBMIT";

    const hasName = tokenSet.has("FIELD_NAME");
    const hasEmail = tokenSet.has("FIELD_EMAIL");

    if (!endsWithSubmit || !hasName || !hasEmail) {
      return null;
    }

    if (new Set(fields).size !== fields.length) {
      return null;
    }

    return { kind: "contactForm", fields };
  }

  return null;
}

export function escapeHtml(value: string): string {
  return value
    .replaceAll("&", "&amp;")
    .replaceAll("<", "&lt;")
    .replaceAll(">", "&gt;")
    .replaceAll('"', "&quot;")
    .replaceAll("'", "&#39;");
}

export function renderUiSpec(spec: UiSpec): string {
  if (spec.kind === "button") {
    const colors: Record<ButtonColor, { background: string; text: string }> = {
      blue: { background: "#2563eb", text: "#ffffff" },
      green: { background: "#16a34a", text: "#ffffff" },
      red: { background: "#dc2626", text: "#ffffff" },
      yellow: { background: "#ca8a04", text: "#111827" },
    };

    const palette = colors[spec.color];

    return `<button type="button" style="padding:10px 16px;border:0;border-radius:8px;background:${palette.background};color:${palette.text};font-weight:700;cursor:pointer;">${escapeHtml(spec.label)}</button>`;
  }

  if (spec.kind === "alert") {
    const styles = {
      warning: {
        border: "#facc15",
        background: "#fef9c3",
        text: "#713f12",
        title: "Warning",
        body: "Please review the information before continuing.",
      },
      success: {
        border: "#4ade80",
        background: "#dcfce7",
        text: "#14532d",
        title: "Success",
        body: "Your changes were saved successfully.",
      },
      danger: {
        border: "#f87171",
        background: "#fee2e2",
        text: "#7f1d1d",
        title: "Error",
        body: "Something went wrong. Please try again.",
      },
    } as const;

    const style = styles[spec.tone];

    return `<div role="alert" style="padding:12px 14px;border:1px solid ${style.border};border-radius:8px;background:${style.background};color:${style.text};font-family:system-ui;"><strong>${style.title}:</strong> ${style.body}</div>`;
  }

  const fields = spec.fields
    .map((field) => {
      const inputType =
        field === "password"
          ? "password"
          : field === "email"
            ? "email"
            : "text";

      const label = field[0].toUpperCase() + field.slice(1);
      const placeholder =
        field === "email"
          ? "you@example.com"
          : field === "password"
            ? "Password"
            : "Your name";

      return `<label>${label}<input name="${field}" type="${inputType}" placeholder="${placeholder}" style="display:block;width:100%;box-sizing:border-box;margin-top:5px;padding:9px;border:1px solid #9ca3af;border-radius:7px;"></label>`;
    })
    .join("");

  return `<form style="display:grid;gap:12px;max-width:380px;padding:18px;border:1px solid #d1d5db;border-radius:12px;font-family:system-ui;">${fields}<button type="submit" style="padding:10px 16px;border:0;border-radius:8px;background:#16a34a;color:#fff;font-weight:700;cursor:pointer;">Submit</button></form>`;
}

export function isUiToken(value: string): value is UiToken {
  return toToken(value) !== null;
}