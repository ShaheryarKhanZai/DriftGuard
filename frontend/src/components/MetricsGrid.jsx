import { fmt, flatten, label } from "../utils.js";

export default function MetricsGrid({ metrics }) {
  const flat = flatten(metrics);
  const entries = Object.entries(flat).filter(([, v]) => v !== null && v !== undefined);
  if (!entries.length) return <p className="muted">No overall metrics were reported.</p>;
  return (
    <dl className="metrics">
      {entries.map(([k, v]) => (
        <div className="metric" key={k}>
          <dt>{label(k)}</dt>
          <dd>{fmt(v)}</dd>
        </div>
      ))}
    </dl>
  );
}
