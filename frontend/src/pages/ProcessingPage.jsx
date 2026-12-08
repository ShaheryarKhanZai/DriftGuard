import ErrorBanner from "../components/ErrorBanner.jsx";

const ICON = { pending: "○", running: "◐", done: "●", failed: "✕", skipped: "–" };

export default function ProcessingPage({ job, uploadPct, error, onBack }) {
  const failed = job?.status === "failed" || (!job && error);
  const stages = job?.stages || [];
  const v = job?.validation;
  return (
    <div className="page">
      <h2>{failed ? "Analysis stopped" : "Analysing your datasets"}</h2>
      {!job && !error && (
        <div className="card">
          <p>Uploading files… {uploadPct}%</p>
          <div className="bar"><div style={{ width: `${uploadPct}%` }} /></div>
        </div>
      )}
      {job && (
        <div className="card">
          <div className="bar" aria-label="progress"><div style={{ width: `${job.progress}%` }} /></div>
          <ol className="stages">
            {stages.map((s) => (
              <li key={s.key} className={`stage st-${s.status}`}>
                <span className="st-icon" aria-hidden>{ICON[s.status]}</span>
                <span className="st-label">{s.label}</span>
                <span className="st-status">{s.status}</span>
                {s.message && <div className="st-msg">{s.message}</div>}
              </li>
            ))}
          </ol>
        </div>
      )}
      {v && (
        <div className="card">
          <h3>Validation</h3>
          {["reference", "production"].map((k) => (
            <div key={k} className="val">
              <strong className="cap">{k}</strong>: <span className={v[k].success ? "good" : "bad"}>{v[k].success ? "passed" : "failed"}</span>
              {v[k].errors.length > 0 && <ul>{v[k].errors.map((e, i) => <li key={i}>{e}</li>)}</ul>}
              {v[k].warnings.length > 0 && <ul className="warn">{v[k].warnings.map((e, i) => <li key={i}>{e}</li>)}</ul>}
            </div>
          ))}
        </div>
      )}
      {job?.error && <ErrorBanner title={`Failed at: ${job.error.stage}`} message={job.error.message} details={job.error.details} />}
      {!job && error && <ErrorBanner message={error} />}
      {failed && <button className="btn btn-primary" onClick={onBack}>Back to upload</button>}
    </div>
  );
}
