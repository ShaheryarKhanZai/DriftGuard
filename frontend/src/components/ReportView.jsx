import { bytes, fmt } from "../utils.js";
import Charts from "./Charts.jsx";
import FeatureTable from "./FeatureTable.jsx";
import LlmPanel from "./LlmPanel.jsx";
import MetricsGrid from "./MetricsGrid.jsx";
import Severity from "./Severity.jsx";

const TYPE_LABEL = { tabular: "Tabular", text: "Text", vision: "Computer Vision", timeseries: "Time Series", audio: "Audio" };

function Section({ title, children }) {
  return (
    <section className="card report-section">
      <h3>{title}</h3>
      {children}
    </section>
  );
}

function DriftTypes({ items }) {
  if (!Array.isArray(items) || !items.length) return null;
  return (
    <>
      <h4 className="sub">Drift types detected</h4>
      <div className="dtypes">
        {items.map((t, i) => (
          <div key={i} className="dtype is-detected">
            <div className="t">{String(t.drift_type).replace(/_/g, " ")} <Severity value={t.severity} /></div>
            <div className="score-bar" aria-hidden><i style={{ width: `${Math.min(100, (Number(t.drift_score) || 0) * 100)}%` }} /></div>
            <div className="s">score {fmt(t.drift_score)}{t.top_feature ? ` · top: ${t.top_feature}` : ""}{t.n_features_detected !== undefined ? ` · ${t.n_features_detected} flagged` : ""}</div>
          </div>
        ))}
      </div>
    </>
  );
}

function Summary({ data }) {
  const entries = Object.entries(data || {}).filter(([, v]) => v !== null && v !== undefined);
  if (!entries.length) return <span className="muted">–</span>;
  return (
    <dl className="kv">
      {entries.map(([k, v]) => (
        <div key={k}><dt>{k.replace(/_/g, " ")}</dt><dd>{typeof v === "object" && !Array.isArray(v) ? JSON.stringify(v) : fmt(v)}</dd></div>
      ))}
    </dl>
  );
}

export default function ReportView({ report }) {
  const d = report.drift || {};
  const o = d.overall || {};
  const ds = report.datasets;
  return (
    <article className="report">
      <header className="report-head">
        <h2>Data drift report</h2>
        <p className="muted">
          {TYPE_LABEL[report.dataset_type] || report.dataset_type} · generated {new Date(report.generated_at).toLocaleString()} · job {report.job_id}
        </p>
      </header>

      <Section title="Overall drift status">
        <div className="status-row">
          <div>
            <div className="muted">Drift detected</div>
            <div className={`big ${o.drift_detected ? "bad" : "good"}`}>{o.drift_detected === undefined ? "Not reported" : fmt(o.drift_detected)}</div>
          </div>
          <div>
            <div className="muted">Severity</div>
            <Severity value={o.severity} large />
          </div>
          {o.score !== undefined && (
            <div>
              <div className="muted">Overall score</div>
              <div className="big">{fmt(o.score)}</div>
            </div>
          )}
        </div>
        <Summary data={Object.fromEntries(Object.entries(o).filter(([k]) => !["drift_detected", "severity", "score", "score_definition"].includes(k)))} />
        {o.score_definition && <details className="def"><summary>How the score is defined</summary><p>{o.score_definition}</p></details>}
        <DriftTypes items={d.metadata?.drift_types_detected} />
        {d.metadata?.method && <p className="def"><strong>Method:</strong> {d.metadata.method}</p>}
      </Section>

      <Section title="Metrics">
        <MetricsGrid metrics={d.metrics} />
      </Section>

      <Section title="Feature-level findings">
        <FeatureTable features={d.features} />
      </Section>

      <Section title="Visualizations">
        <Charts distributions={d.distributions} timeseries={d.timeseries} charts={d.charts} plots={d.plots} />
      </Section>

      <Section title="Interpretation, causes and recommendations">
        <LlmPanel llm={report.llm} />
      </Section>

      <Section title="Dataset comparison">
        <div className="table-wrap">
          <table className="table">
            <thead><tr><th>Dataset</th><th>File</th><th>Size</th><th>Validation</th><th>Summary</th></tr></thead>
            <tbody>
              {["reference", "production"].map((k) => (
                <tr key={k}>
                  <td className="cap">{k}</td>
                  <td>{ds[k].file?.name}</td>
                  <td>{bytes(ds[k].file?.size_bytes)}</td>
                  <td><span className={ds[k].validation.success ? "good" : "bad"}>{ds[k].validation.success ? "Passed" : "Failed"}</span></td>
                  <td><Summary data={ds[k].validation.summary} /></td>
                </tr>
              ))}
            </tbody>
          </table>
        </div>
        <p>Compatibility: <strong className={report.compatibility.compatible ? "good" : "bad"}>{report.compatibility.compatible ? "Compatible" : "Incompatible"}</strong></p>
      </Section>

      <Section title="Warnings and limitations">
        {report.warnings.length === 0 && report.limitations.length === 0 && <p className="muted">None reported.</p>}
        {report.warnings.length > 0 && (<><h4 className="sub">Warnings</h4><ul>{report.warnings.map((w, i) => <li key={i}>{w}</li>)}</ul></>)}
        {report.limitations.length > 0 && (<><h4 className="sub">Limitations</h4><ul>{report.limitations.map((w, i) => <li key={i}>{typeof w === "string" ? w : fmt(w)}</li>)}</ul></>)}
      </Section>
    </article>
  );
}
