import { GRID, INK, MUTED, PALETTE, PROD, REF, seriesColor } from "./theme.js";

const baseAxis = { gridcolor: GRID, zerolinecolor: GRID, linecolor: GRID, tickfont: { size: 10, color: MUTED }, automargin: true };

export function baseLayout(extra = {}) {
  return {
    paper_bgcolor: "rgba(0,0,0,0)", plot_bgcolor: "rgba(0,0,0,0)",
    font: { family: "Inter, system-ui, sans-serif", size: 11, color: INK },
    margin: { l: 48, r: 14, t: 28, b: 40 },
    hoverlabel: { bgcolor: "#14141f", bordercolor: "rgba(255,255,255,.15)", font: { color: INK, size: 12 } },
    legend: { orientation: "h", y: 1.14, x: 0, font: { size: 10, color: MUTED } },
    xaxis: { ...baseAxis }, yaxis: { ...baseAxis },
    ...extra,
  };
}

const nz = (a) => (a || []).map((v) => (v === undefined ? null : v));

/** {x:[...], series:{name:[...]}, type} -> plotly figure (used for distributions, time series, charts). */
export function seriesFigure({ x = [], series = {}, type = "line", xLabel, yLabel, categorical = false }) {
  const names = Object.keys(series);
  const data = names.map((n, i) => {
    const c = seriesColor(n, null, i);
    return type === "bar"
      ? { type: "bar", name: n, x, y: nz(series[n]), marker: { color: c, line: { width: 0 } }, opacity: 0.9 }
      : { type: "scatter", mode: "lines", name: n, x, y: nz(series[n]), line: { color: c, width: 1.8 }, connectgaps: true };
  });
  const layout = baseLayout({ barmode: "group", showlegend: names.length > 1, bargap: 0.18 });
  layout.xaxis = { ...baseAxis, title: { text: xLabel || "", font: { size: 10, color: MUTED } }, type: categorical ? "category" : undefined };
  layout.yaxis = { ...baseAxis, title: { text: yLabel || "", font: { size: 10, color: MUTED } } };
  return { data, layout, height: 270 };
}

const SEQ = [[0, "#0b0b16"], [0.35, "#4b3bd1"], [0.7, "#c05cff"], [1, "#ffc26a"]];
const DIV = [[0, "#6aa7ff"], [0.5, "#0e0e18"], [1, "#ff6aa8"]];

/** One matplotlib-derived panel spec (see backend _figspec.py) -> plotly figure. */
export function panelFigure(panel) {
  const data = [], shapes = [], annotations = [];
  let overlay = false, heat = false, colorIdx = 0;
  const bars = panel.series.filter((s) => s.type === "bar");
  if (bars.length > 1 && bars.some((b) => (b.alpha ?? 1) < 1)) overlay = true;
  const horizontal = bars.some((b) => b.orientation === "h");

  panel.series.forEach((s) => {
    if (s.type === "bar") {
      const c = seriesColor(s.name, s.color, colorIdx++);
      data.push(s.orientation === "h"
        ? { type: "bar", orientation: "h", name: s.name, y: s.pos, x: s.value, width: s.size, marker: { color: c }, opacity: s.alpha ?? 1 }
        : { type: "bar", name: s.name, x: s.pos, y: s.value, width: s.size, marker: { color: c }, opacity: s.alpha ?? 1 });
    } else if (s.type === "line") {
      const c = seriesColor(s.name, s.color, colorIdx++);
      data.push({ type: "scatter", mode: s.mode === "markers" ? "markers" : "lines", name: s.name, x: s.x, y: s.y, line: { color: c, width: 1.6 }, marker: { color: c, size: 5 }, connectgaps: false });
    } else if (s.type === "scatter") {
      const c = seriesColor(s.name, s.color, colorIdx++);
      data.push({ type: "scatter", mode: "markers", name: s.name, x: s.x, y: s.y, marker: { color: c, size: 5, opacity: 0.65 } });
    } else if (s.type === "heatmap") {
      heat = true;
      const diverging = s.zmin !== null && s.zmax !== null && s.zmin < 0 && s.zmax > 0;
      data.push({ type: "heatmap", z: s.z, x: s.x, y: s.y, zmin: s.zmin ?? undefined, zmax: s.zmax ?? undefined, colorscale: diverging ? DIV : SEQ,
        colorbar: { thickness: 8, len: 0.9, tickfont: { size: 9, color: MUTED }, outlinewidth: 0 }, hoverongaps: false });
    } else if (s.type === "vline") {
      shapes.push({ type: "line", x0: s.x, x1: s.x, yref: "paper", y0: 0, y1: 1, line: { color: "#ffc26a", width: 1.2, dash: "dash" } });
      if (s.name) annotations.push({ x: s.x, y: 1, yref: "paper", text: s.name, showarrow: false, font: { size: 9, color: "#ffc26a" }, yanchor: "bottom" });
    } else if (s.type === "hline") {
      shapes.push({ type: "line", y0: s.y, y1: s.y, xref: "paper", x0: 0, x1: 1, line: { color: "#ffc26a", width: 1.2, dash: "dash" } });
    }
  });

  const named = data.filter((d) => d.name).length;
  const layout = baseLayout({ barmode: overlay ? "overlay" : "group", shapes, annotations, showlegend: named > 1 && !heat, bargap: 0.05 });
  const ax = (title, ticks, scale, rev) => ({
    ...baseAxis, title: { text: title || "", font: { size: 10, color: MUTED } },
    type: scale === "log" ? "log" : undefined, autorange: rev ? "reversed" : true,
    ...(ticks ? { tickmode: "array", tickvals: ticks.tickvals, ticktext: ticks.ticktext } : {}),
  });
  layout.xaxis = ax(panel.xlabel, panel.xticks, panel.xscale, panel.xreversed);
  layout.yaxis = ax(panel.ylabel, panel.yticks, panel.yscale, panel.yreversed);
  if (heat) { layout.xaxis.showgrid = false; layout.yaxis.showgrid = false; }
  if (horizontal && panel.yticks) layout.margin.l = 90;
  return { data, layout, height: heat ? 320 : 270 };
}

export { PALETTE, PROD, REF };
