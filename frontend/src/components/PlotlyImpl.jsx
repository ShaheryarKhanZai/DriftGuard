import Plotly from "plotly.js-cartesian-dist-min";
import createPlotlyComponent from "react-plotly.js/factory";

const Plot = createPlotlyComponent(Plotly);
const CONFIG = { displaylogo: false, responsive: true, modeBarButtonsToRemove: ["lasso2d", "select2d", "autoScale2d"], toImageButtonOptions: { format: "png", scale: 2 } };

export default function PlotlyImpl({ data, layout, height = 270 }) {
  return <Plot data={data} layout={{ ...layout, height, autosize: true }} config={CONFIG} useResizeHandler style={{ width: "100%", height }} />;
}
