import { Suspense, lazy } from "react";

const Impl = lazy(() => import("./PlotlyImpl.jsx"));

/** Interactive chart card. Plotly is loaded on demand so the upload page stays light. */
export default function PlotlyChart({ title, subtitle, figure, wide }) {
  if (!figure || !figure.data?.length) return null;
  return (
    <figure className={`chart ${wide ? "chart-wide" : ""}`}>
      {title && <figcaption>{title}</figcaption>}
      {subtitle && <div className="chart-sub">{subtitle}</div>}
      <Suspense fallback={<div className="chart-skel" style={{ height: figure.height || 270 }} />}>
        <Impl data={figure.data} layout={figure.layout} height={figure.height} />
      </Suspense>
    </figure>
  );
}
