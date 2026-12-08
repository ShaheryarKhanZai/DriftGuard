import { useMemo, useState } from "react";
import { fmt, flatten, label } from "../utils.js";
import Severity from "./Severity.jsx";

const LEAD = ["name", "drift_type", "drift_detected", "severity", "score", "p_value"];
const HIDDEN = ["score_definition", "feature_type"];

export default function FeatureTable({ features }) {
  const [q, setQ] = useState("");
  const [dt, setDt] = useState("all");
  const [only, setOnly] = useState(false);
  const [sort, setSort] = useState({ key: null, dir: 1 });

  const { rows, cols } = useMemo(() => {
    const rows = (features || []).map((f, i) => {
      const { metrics, details, ...rest } = f || {};
      return { name: `feature_${i}`, ...flatten(rest), ...flatten(metrics || {}) };
    });
    const set = new Set();
    rows.forEach((r) => Object.keys(r).forEach((k) => set.add(k)));
    const extra = [...set].filter((k) => !LEAD.includes(k) && !HIDDEN.includes(k) && rows.some((r) => typeof r[k] !== "object" || r[k] === null));
    return { rows, cols: [...LEAD.filter((k) => set.has(k)), ...extra] };
  }, [features]);

  const shown = useMemo(() => {
    let r = rows.filter((x) => (!q || String(x.name).toLowerCase().includes(q.toLowerCase())) && (dt === "all" || x.drift_type === dt) && (!only || x.drift_detected === true));
    if (sort.key) {
      r = [...r].sort((a, b) => {
        const x = a[sort.key], y = b[sort.key];
        if (x === y) return 0;
        if (x === undefined || x === null) return 1;
        if (y === undefined || y === null) return -1;
        return (typeof x === "number" && typeof y === "number" ? x - y : String(x).localeCompare(String(y))) * sort.dir;
      });
    }
    return r;
  }, [rows, q, sort, dt, only]);
  const driftTypes = useMemo(() => [...new Set(rows.map((r) => r.drift_type).filter(Boolean))], [rows]);

  if (!rows.length) return <p className="muted">No feature-level findings were reported.</p>;
  const drifted = rows.filter((r) => r.drift_detected === true).length;

  return (
    <div>
      <div className="row row-between no-print">
        <div className="row">
          <input className="input" placeholder="Filter by name" value={q} onChange={(e) => setQ(e.target.value)} aria-label="Filter by name" />
          {driftTypes.length > 0 && (
            <select className="input" value={dt} onChange={(e) => setDt(e.target.value)} aria-label="Filter by drift type">
              <option value="all">All drift types</option>
              {driftTypes.map((t) => <option key={t} value={t}>{label(t)}</option>)}
            </select>
          )}
          <label className="row"><input type="checkbox" checked={only} onChange={(e) => setOnly(e.target.checked)} /> Drifted only</label>
        </div>
        <span className="muted">{shown.length} of {rows.length} features{rows.some((r) => "drift_detected" in r) ? ` · ${drifted} drifted` : ""}</span>
      </div>
      <div className="table-wrap">
        <table className="table">
          <thead>
            <tr>
              {cols.map((c) => (
                <th key={c} aria-sort={sort.key === c ? (sort.dir > 0 ? "ascending" : "descending") : "none"}>
                  <button className="th-btn" onClick={() => setSort((s) => ({ key: c, dir: s.key === c ? -s.dir : 1 }))}>
                    {label(c)}{sort.key === c ? (sort.dir > 0 ? " ▲" : " ▼") : ""}
                  </button>
                </th>
              ))}
            </tr>
          </thead>
          <tbody>
            {shown.map((r, i) => (
              <tr key={i} className={r.drift_detected === true ? "drifted" : ""}>
                {cols.map((c) => (
                  <td key={c}>{c === "severity" && r[c] ? <Severity value={r[c]} /> : c === "drift_type" && r[c] ? label(r[c]) : fmt(r[c])}</td>
                ))}
              </tr>
            ))}
          </tbody>
        </table>
      </div>
    </div>
  );
}
