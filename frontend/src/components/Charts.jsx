import { useState } from "react";
import { label } from "../utils.js";
import { panelFigure, seriesFigure } from "../chartSpecs.js";
import PlotlyChart from "./PlotlyChart.jsx";

function Limited({ items, render, step = 6 }) {
  const [n, setN] = useState(step);
  return (
    <>
      <div className="chart-grid">{items.slice(0, n).map(render)}</div>
      {items.length > n && <button className="btn btn-ghost no-print" onClick={() => setN(n + step)}>Show {Math.min(step, items.length - n)} more ({items.length - n} left)</button>}
    </>
  );
}

/** Photos from the datasets (not charts): shown as a labelled thumbnail grid. */
function Samples({ panels }) {
  const rows = {};
  panels.forEach((p) => { (rows[p.row ?? 0] = rows[p.row ?? 0] || []).push(p); });
  return (
    <div className="samples">
      {Object.entries(rows).sort((a, b) => a[0] - b[0]).map(([r, ps]) => (
        <div className="sample-row" key={r}>
          <div className="sample-label">{ps.find((p) => p.ylabel)?.ylabel || (Number(r) === 0 ? "reference" : "production")}</div>
          <div className="sample-strip">{ps.map((p, i) => <img key={i} src={p.series.find((s) => s.type === "image").src} alt={p.title || "sample"} />)}</div>
        </div>
      ))}
    </div>
  );
}

function FigureBlock({ plot, open }) {
  const panels = plot.spec?.panels || [];
  const images = panels.filter((p) => p.series.some((s) => s.type === "image"));
  const charts = panels.filter((p) => !p.series.some((s) => s.type === "image"));
  if (!panels.length) return null;
  return (
    <details className="figure" open={open}>
      <summary><span>{plot.title}</span><em>{plot.description}</em></summary>
      {images.length > 0 && <Samples panels={images} />}
      <div className="chart-grid">
        {charts.map((p, i) => (
          <PlotlyChart key={i} title={p.title || undefined} subtitle={p.notes?.length ? p.notes.join(" · ") : undefined} figure={panelFigure(p)} />
        ))}
      </div>
    </details>
  );
}

const Sub = ({ children }) => <h4 className="sub">{children}</h4>;

export default function Charts({ distributions = [], timeseries = [], charts = [], plots = [] }) {
  const figs = plots.filter((p) => p.spec?.panels?.length);
  if (!distributions.length && !timeseries.length && !charts.length && !figs.length) return <p className="muted">No visualization data was reported.</p>;
  return (
    <div>
      {charts.length > 0 && (
        <section>
          <Sub>Overview</Sub>
          <Limited items={charts} render={(c, i) => (
            <PlotlyChart key={i} title={c.title || `Chart ${i + 1}`} figure={seriesFigure({ x: c.x, series: c.series, type: c.type === "bar" ? "bar" : "line", xLabel: c.x_label, yLabel: c.y_label, categorical: c.type === "bar" })} />
          )} />
        </section>
      )}
      {distributions.length > 0 && (
        <section>
          <Sub>Distribution comparison</Sub>
          <Limited items={distributions} render={(d, i) => (
            <PlotlyChart key={i} title={label(d.feature || d.name || `Feature ${i + 1}`)} subtitle={d.drift_type ? label(d.drift_type) : undefined}
              figure={seriesFigure({ x: d.labels || d.bins || (d.reference || []).map((_, j) => j), series: d.series || { reference: d.reference, production: d.production }, type: "bar", xLabel: d.x_label, yLabel: d.y_label || "share", categorical: true })} />
          )} />
        </section>
      )}
      {timeseries.length > 0 && (
        <section>
          <Sub>Time series</Sub>
          <Limited items={timeseries} render={(t, i) => (
            <PlotlyChart key={i} title={label(t.name || t.title || `Series ${i + 1}`)} figure={seriesFigure({ x: t.x || t.timestamps || [], series: t.series || {}, type: "line", xLabel: t.x_label, yLabel: t.y_label })} />
          )} />
        </section>
      )}
      {figs.length > 0 && (
        <section>
          <Sub>Detailed analysis figures</Sub>
          <p className="muted small">Every chart is interactive: hover for values, drag to zoom, double-click to reset.</p>
          {figs.map((p, i) => <FigureBlock key={i} plot={p} open={i === 0} />)}
        </section>
      )}
    </div>
  );
}
