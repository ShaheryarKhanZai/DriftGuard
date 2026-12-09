import { useEffect, useRef, useState } from "react";
import { createJob, getHealth, getJob } from "./services/api.js";
import ProcessingPage from "./pages/ProcessingPage.jsx";
import ResultsPage from "./pages/ResultsPage.jsx";
import UploadPage from "./pages/UploadPage.jsx";

const STEPS = [["upload", "Upload"], ["processing", "Processing"], ["results", "Results"]];

export default function App() {
  const [step, setStep] = useState("upload");
  const [job, setJob] = useState(null);
  const [jobId, setJobId] = useState(null);
  const [uploadPct, setUploadPct] = useState(0);
  const [error, setError] = useState(null);
  const [backendDown, setBackendDown] = useState(false);
  const [mock, setMock] = useState(false);
  const timer = useRef(null);

  useEffect(() => {
    getHealth().then((h) => setMock(h.mock_enabled)).catch(() => setBackendDown(true));
  }, []);

  useEffect(() => {
    if (!jobId) return;
    let stop = false;
    const tick = async () => {
      try {
        const j = await getJob(jobId);
        if (stop) return;
        setJob(j);
        if (j.status === "completed") { setStep("results"); return; }
        if (j.status === "failed") return;
      } catch (e) {
        if (stop) return;
        setError(e.message);
        return;
      }
      timer.current = setTimeout(tick, 900);
    };
    tick();
    return () => { stop = true; clearTimeout(timer.current); };
  }, [jobId]);

  const run = async (type, ref, prod) => {
    setError(null); setJob(null); setJobId(null); setUploadPct(0); setStep("processing");
    try {
      const { job_id } = await createJob(type, ref, prod, setUploadPct);
      setJobId(job_id);
    } catch (e) {
      setError(e.message);
    }
  };
  const reset = () => { setStep("upload"); setJob(null); setJobId(null); };

  return (
    <div className="app">
      <header className="topbar no-print">
        <div className="brand"><i className="brand-mark" aria-hidden /><h1><span>DriftGuard</span></h1></div>
        <nav className="steps" aria-label="Progress">
          {STEPS.map(([id, name]) => (
            <span key={id} className={`step ${step === id ? "on" : ""}`} aria-current={step === id ? "step" : undefined}>{name}</span>
          ))}
        </nav>
      </header>
      {mock && <div className="banner banner-warn mock-banner no-print">Mock mode is on. Results are sample data for UI development, not real analysis.</div>}
      <main>
        {step === "upload" && <UploadPage onRun={run} error={error} backendDown={backendDown} />}
        {step === "processing" && <ProcessingPage job={job} uploadPct={uploadPct} error={error} onBack={reset} />}
        {step === "results" && job?.report && <ResultsPage report={job.report} onNew={reset} />}
      </main>
    </div>
  );
}
