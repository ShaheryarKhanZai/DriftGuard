import { useState } from "react";
import DatasetTypeSelector, { TYPES } from "../components/DatasetTypeSelector.jsx";
import ErrorBanner from "../components/ErrorBanner.jsx";
import FileField from "../components/FileField.jsx";

const ext = (n) => { const i = n.lastIndexOf("."); return i < 0 ? "" : n.slice(i).toLowerCase(); };

/** Quick client-side relevance check. The server re-validates the content. */
function check(files, type) {
  if (!files.length) return null;
  const zips = files.filter((f) => ext(f.name) === ".zip");
  if (zips.length && files.length > 1) return "Upload either one ZIP or individual files, not both.";
  if (zips.length) return null;
  const allowed = TYPES.find((t) => t.id === type).exts;
  const bad = files.filter((f) => !allowed.includes(ext(f.name)));
  if (bad.length) return `${bad.length} file(s) are not valid for this type (e.g. ${bad[0].name}). Allowed: ${allowed.join(", ")} or a .zip.`;
  return null;
}

export default function UploadPage({ onRun, error, backendDown }) {
  const [type, setType] = useState("tabular");
  const [ref, setRef] = useState([]);
  const [prod, setProd] = useState([]);
  const exts = TYPES.find((t) => t.id === type).exts;
  const accept = [".zip", ...exts].join(",");
  const re = check(ref, type), pe = check(prod, type);
  const ready = ref.length && prod.length && !re && !pe;

  return (
    <div className="page">
      <section className="hero">
        <div>
          <span className="eyebrow">Data drift detection</span>
          <h2>Catch the shift <span className="grad-text">before your model does.</span></h2>
          <p className="muted lead-in">Upload the data your model was built on (reference) and the data it sees now (production). Each can be one ZIP or plain data files. DriftGuard checks that they fit the chosen type, then measures drift across tabular, text, image, time-series and audio data.</p>
        </div>
        <div className="hole" aria-hidden><div className="hole-core" /></div>
      </section>
      {backendDown && <ErrorBanner title="Backend unreachable" message="Start the FastAPI server (see README) and reload this page." />}
      <ErrorBanner message={error} />
      <div className="card"><DatasetTypeSelector value={type} onChange={setType} /></div>
      <div className="grid-2">
        <FileField role="ref" title="Reference dataset" files={ref} onFiles={setRef} accept={accept} error={re} />
        <FileField role="prod" title="Production dataset" files={prod} onFiles={setProd} accept={accept} error={pe} />
      </div>
      <div className="row">
        <button className="btn btn-primary" disabled={!ready} onClick={() => onRun(type, ref, prod)}>Run analysis</button>
        {!ready && <span className="muted">Choose a type and both datasets to continue.</span>}
      </div>
    </div>
  );
}
