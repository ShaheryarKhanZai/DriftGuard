// One place for chart colours so every chart matches the UI.
export const REF = "#7aa2ff";
export const PROD = "#ff6aa8";
export const PALETTE = ["#b28cff", "#5fe3c0", "#ffc26a", "#8be0ff", "#ff8a7a", "#a3e635"];
export const INK = "#e6e6f2";
export const MUTED = "#8b8ba3";
export const GRID = "rgba(255,255,255,0.07)";

// Colours matplotlib used in the drift models (reference = blue, production = orange).
const MPL_REF = "#1f77b4";
const MPL_PROD = "#d95f02";

/** Pick a theme colour for a series from its name or its original colour. */
export function seriesColor(name, original, i = 0) {
  const n = String(name || "").toLowerCase();
  const o = String(original || "").toLowerCase();
  if (o === MPL_REF) return REF;
  if (o === MPL_PROD) return PROD;
  if (/(^|\s)reference/.test(n) && !/production/.test(n)) return REF;
  if (/production/.test(n) && !/reference/.test(n)) return PROD;
  if (n === "ref") return REF;
  if (n === "prod") return PROD;
  if (o && o !== "#d0d0d0" && o !== "#000000" && o !== "#7f7f7f") return o;
  return PALETTE[i % PALETTE.length];
}
