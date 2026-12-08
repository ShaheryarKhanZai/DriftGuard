import { useRef, useState } from "react";
import { bytes } from "../utils.js";

/** files: File[]. Accepts one ZIP, or one/many plain files of the selected type. */
export default function FileField({ title, role, files, onFiles, accept, disabled, error }) {
  const ref = useRef(null);
  const [over, setOver] = useState(false);
  const total = files.reduce((a, f) => a + f.size, 0);
  const pick = (list) => list && list.length && onFiles(Array.from(list));
  return (
    <div
      className={`drop drop-${role} ${over ? "over" : ""} ${files.length ? "has" : ""}`}
      onDragOver={(e) => { e.preventDefault(); setOver(true); }}
      onDragLeave={() => setOver(false)}
      onDrop={(e) => { e.preventDefault(); setOver(false); !disabled && pick(e.dataTransfer.files); }}
    >
      <div className="drop-title">{title}</div>
      {files.length ? (
        <div className="drop-file">
          <div className="fname">{files.length === 1 ? files[0].name : `${files.length} files`}</div>
          <div className="muted">{bytes(total)}</div>
          {files.length > 1 && <ul className="files-list">{files.slice(0, 50).map((f, i) => <li key={i}>{f.name}</li>)}{files.length > 50 && <li>…</li>}</ul>}
        </div>
      ) : (
        <p className="muted">Drop a ZIP or the data files here.</p>
      )}
      {error && <p className="field-error">{error}</p>}
      <div className="row">
        <button type="button" className="btn btn-quiet" disabled={disabled} onClick={() => ref.current?.click()}>
          {files.length ? "Replace" : "Choose files"}
        </button>
        {files.length > 0 && <button type="button" className="btn btn-quiet" disabled={disabled} onClick={() => onFiles([])}>Remove</button>}
      </div>
      <input ref={ref} type="file" multiple accept={accept} hidden onChange={(e) => { pick(e.target.files); e.target.value = ""; }} />
    </div>
  );
}
