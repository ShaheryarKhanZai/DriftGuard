import ReportView from "../components/ReportView.jsx";

export default function ResultsPage({ report, onNew }) {
  return (
    <div className="page page-wide">
      <div className="row row-between no-print toolbar">
        <button className="btn btn-quiet" onClick={onNew}>New analysis</button>
        <div className="row">
          <span className="muted">In the print dialog, choose "Save as PDF".</span>
          <button className="btn btn-primary" onClick={() => window.print()}>Export PDF / Print</button>
        </div>
      </div>
      <ReportView report={report} />
    </div>
  );
}
