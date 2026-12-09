import { fmt } from "../utils.js";

const COLORS = { none: "#4ade80", low: "#a3e635", medium: "#fbbf24", moderate: "#fbbf24", high: "#fb7185", critical: "#f43f5e" };

/** Circular gauge for a 0..1 drift score. */
export default function ScoreRing({ score, severity }) {
  const v = Math.max(0, Math.min(1, Number(score) || 0));
  const r = 52, c = 2 * Math.PI * r;
  const col = COLORS[String(severity || "").toLowerCase()] || "#b28cff";
  return (
    <div className="ring" role="img" aria-label={`Drift score ${fmt(score)}`}>
      <svg viewBox="0 0 140 140" width="140" height="140">
        <defs>
          <linearGradient id="rg" x1="0" y1="0" x2="1" y2="1"><stop offset="0" stopColor="#7c5cff" /><stop offset="1" stopColor={col} /></linearGradient>
        </defs>
        <circle cx="70" cy="70" r={r} fill="none" stroke="rgba(255,255,255,.08)" strokeWidth="10" />
        <circle cx="70" cy="70" r={r} fill="none" stroke="url(#rg)" strokeWidth="10" strokeLinecap="round" strokeDasharray={`${v * c} ${c}`} transform="rotate(-90 70 70)" />
      </svg>
      <div className="ring-num"><strong>{fmt(Number(v.toFixed(2)))}</strong><span>drift score</span></div>
    </div>
  );
}
