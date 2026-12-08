export default function ErrorBanner({ title = "Something went wrong", message, details }) {
  if (!message) return null;
  return (
    <div className="banner banner-error" role="alert">
      <strong>{title}</strong>
      <p>{message}</p>
      {Array.isArray(details) && details.length > 0 && (
        <ul>{details.slice(0, 15).map((d, i) => <li key={i}>{String(d)}</li>)}</ul>
      )}
    </div>
  );
}
