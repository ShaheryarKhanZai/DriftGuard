import { fmt } from "../utils.js";
import Feedback from "./Feedback.jsx";
import Severity from "./Severity.jsx";

function List({ title, items }) {
  if (!items?.length) return null;
  return (
    <div className="llm-block">
      <h4 className="sub">{title}</h4>
      <ul>{items.map((x, i) => <li key={i}>{typeof x === "string" ? x : fmt(x)}</li>)}</ul>
    </div>
  );
}

export default function LlmPanel({ llm, jobId }) {
  if (!llm) return null;
  if (llm.status !== "ok" || !llm.interpretation) {
    const title = { unavailable: "Interpreter not installed", invalid_response: "Interpreter returned an invalid response", failed: "Interpreter failed" }[llm.status] || "No interpretation";
    return (
      <div className="banner banner-warn">
        <strong>{title}</strong>
        <p>{llm.message}</p>
        <p className="muted">No interpretation is shown because none was produced. Nothing was generated on the model's behalf.</p>
      </div>
    );
  }
  const i = llm.interpretation;
  const a = i.drift_assessment || {};
  return (
    <div>
      <p className="lead">{i.overall_conclusion}</p>
      <div className="row assess">
        <span>Drift detected: <strong>{fmt(a.drift_detected)}</strong></span>
        <span>Severity: <Severity value={a.severity} /></span>
        <span>Confidence: <strong>{fmt(a.confidence)}</strong></span>
      </div>
      <List title="Findings" items={i.findings} />
      <List title="Possible causes" items={i.possible_causes} />
      <List title="Recommendations" items={i.recommendations} />
      <List title="Limitations" items={i.limitations} />
      {jobId && <Feedback jobId={jobId} />}
    </div>
  );
}
