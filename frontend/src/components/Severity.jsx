const KNOWN = ["none", "low", "medium", "moderate", "high", "critical"];

export default function Severity({ value, large }) {
  const v = String(value ?? "unknown").toLowerCase();
  const cls = KNOWN.includes(v) ? v : "unknown";
  return <span className={`sev sev-${cls} ${large ? "sev-lg" : ""}`}>{v}</span>;
}
