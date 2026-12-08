export const TYPES = [
  { id: "tabular", label: "Tabular", hint: "CSV, Parquet, Excel, JSON", exts: [".csv", ".tsv", ".parquet", ".xlsx", ".xls", ".json", ".jsonl"] },
  { id: "text", label: "Text", hint: "TXT, MD, JSON, JSONL, CSV", exts: [".txt", ".md", ".json", ".jsonl", ".csv", ".tsv"] },
  { id: "vision", label: "Computer Vision", hint: "PNG, JPG, WEBP, TIFF", exts: [".png", ".jpg", ".jpeg", ".bmp", ".gif", ".webp", ".tif", ".tiff"] },
  { id: "timeseries", label: "Time Series", hint: "CSV, TSV, Parquet", exts: [".csv", ".tsv", ".parquet"] },
  { id: "audio", label: "Audio", hint: "WAV, MP3, FLAC, OGG, M4A", exts: [".wav", ".mp3", ".flac", ".ogg", ".m4a"] },
];

export default function DatasetTypeSelector({ value, onChange, disabled }) {
  return (
    <fieldset className="types" disabled={disabled}>
      <legend>Dataset type</legend>
      {TYPES.map((t) => (
        <label key={t.id} className={`type ${value === t.id ? "on" : ""}`}>
          <input type="radio" name="dtype" value={t.id} checked={value === t.id} onChange={() => onChange(t.id)} />
          <span className="type-name">{t.label}</span>
          <span className="type-hint">{t.hint}</span>
        </label>
      ))}
    </fieldset>
  );
}
