import { useState } from "react";
import { postFeedback } from "../services/api.js";

/** Thumbs up/down on the interpretation. Stored as labelled data for the next training run. */
export default function Feedback({ jobId }) {
  const [state, setState] = useState("idle"); // idle | down | sending | done | error
  const [comment, setComment] = useState("");

  const send = async (rating) => {
    setState("sending");
    try { await postFeedback(jobId, rating, rating === "down" ? comment : ""); setState("done"); } catch { setState("error"); }
  };
  if (state === "done") return <p className="muted small no-print">Thanks. Your feedback helps improve the interpreter.</p>;
  return (
    <div className="feedback no-print">
      <span className="muted small">Was this interpretation useful?</span>
      <button className="btn btn-quiet" disabled={state === "sending"} onClick={() => send("up")}>Helpful</button>
      <button className="btn btn-quiet" disabled={state === "sending"} onClick={() => setState("down")}>Not helpful</button>
      {state === "down" && (
        <div className="feedback-form">
          <textarea className="input" rows={2} maxLength={500} placeholder="What was wrong or missing? (optional)" value={comment} onChange={(e) => setComment(e.target.value)} />
          <button className="btn btn-primary" onClick={() => send("down")}>Send</button>
        </div>
      )}
      {state === "error" && <span className="bad small">Could not send feedback.</span>}
    </div>
  );
}
