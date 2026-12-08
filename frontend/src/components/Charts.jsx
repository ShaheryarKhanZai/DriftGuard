import { useState } from "react";
import { Bar, BarChart, CartesianGrid, Legend, Line, LineChart, ResponsiveContainer, Tooltip, XAxis, YAxis } from "recharts";
import { assetUrl } from "../services/api.js";
import { label } from "../utils.js";

const COLORS = { reference: "#2f6f9f", production: "#d1731f" };
const FALLBACK = ["#2f6f9f", "#d1731f", "#4d8f5b", "#8a5fa8", "#b04a5a", "#667"];
const color = (name, i) => COLORS[String(name).toLowerCase()] || FALLBACK[i % FALLBACK.length];

/** Generic series chart: {x:[...], series:{name:[...]}} */
function SeriesChart({ title, x = [], series = {}, type = "line", xLabel, yLabel }) {
  const names = Object.keys(series);
  if (!x.length || !names.length) return null;
  const data = x.map((xv, i) => {
    const row = { x: xv };
    names.forEach((n) => { row[n] = Array.isArray(series[n]) ? series[n][i] : undefined; });
    return row;
  });
  const Chart = type === "bar" ? BarChart : LineChart;
  return (
    <figure className="chart">
      <figcaption>{title}</figcaption>
      <ResponsiveContainer width="100%" height={260}>
        <Chart data={data} margin={{ top: 8, right: 12, left: 0, bottom: xLabel ? 18 : 0 }}>
          <CartesianGrid stroke="#e3e8ee" vertical={false} />
          <XAxis dataKey="x" tick={{ fontSize: 11 }} minTickGap={24} label={xLabel ? { value: xLabel, position: "insideBottom", offset: -8, fontSize: 11 } : undefined} />
          <YAxis tick={{ fontSize: 11 }} width={48} label={yLabel ? { value: yLabel, angle: -90, position: "insideLeft", fontSize: 11 } : undefined} />
          <Tooltip />
          {names.length > 1 && <Legend />}
          {names.map((n, i) =>
            type === "bar"
              ? <Bar key={n} dataKey={n} fill={color(n, i)} isAnimationActive={false} />
              : <Line key={n} dataKey={n} stroke={color(n, i)} dot={false} strokeWidth={2} isAnimationActive={false} connectNulls />
          )}
        </Chart>
      </ResponsiveContainer>
    </figure>
  );
}

function Limited({ items, render, step = 6 }) {
  const [n, setN] = useState(step);
  return (
    <>
      <div className="chart-grid">{items.slice(0, n).map(render)}</div>
      {items.length > n && (
        <button className="btn btn-quiet no-print" onClick={() => setN(n + step)}>Show more ({items.length - n} left)</button>
      )}
    </>
  );
}

const Sub = ({ children }) => <h4 className="sub">{children}</h4>;

export default function Charts({ distributions = [], timeseries = [], charts = [], plots = [] }) {
  const has = distributions.length || timeseries.length || charts.length || plots.length;
  if (!has) return <p className="muted">No visualization data was reported.</p>;
  return (
    <div>
      {distributions.length > 0 && (
        <section>
          <Sub>Distribution comparison</Sub>
          <Limited
            items={distributions}
            render={(d, i) => {
              const series = d.series || { reference: d.reference, production: d.production };
              return <SeriesChart key={i} title={label(d.feature || d.name || `Feature ${i + 1}`)} x={d.labels || d.bins || (series.reference || []).map((_, j) => j)} series={series} type="bar" xLabel={d.x_label} yLabel={d.y_label} />;
            }}
          />
        </section>
      )}
      {timeseries.length > 0 && (
        <section>
          <Sub>Time series</Sub>
          <Limited items={timeseries} render={(t, i) => <SeriesChart key={i} title={label(t.name || t.title || `Series ${i + 1}`)} x={t.x || t.timestamps || []} series={t.series || {}} type="line" xLabel={t.x_label} yLabel={t.y_label} />} />
        </section>
      )}
      {charts.length > 0 && (
        <section>
          <Sub>Additional charts</Sub>
          <Limited items={charts} render={(c, i) => <SeriesChart key={i} title={c.title || `Chart ${i + 1}`} x={c.x || []} series={c.series || {}} type={c.type === "bar" ? "bar" : "line"} xLabel={c.x_label} yLabel={c.y_label} />} />
        </section>
      )}
      {plots.length > 0 && (
        <section>
          <Sub>Generated plots</Sub>
          <div className="chart-grid">
            {plots.map((p, i) => (
              <figure className="chart" key={i}>
                <figcaption>{p.title || `Plot ${i + 1}`}</figcaption>
                {p.url || p.data_uri
                  ? <img className="plot" src={p.data_uri || assetUrl(p.url)} alt={p.title || `Plot ${i + 1}`} />
                  : <p className="muted">{p.error || "Plot unavailable"}</p>}
                {p.description && <p className="muted">{p.description}</p>}
              </figure>
            ))}
          </div>
        </section>
      )}
    </div>
  );
}
