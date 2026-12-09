const BASE = import.meta.env.VITE_API_BASE_URL || "";

export const assetUrl = (u) => (u && u.startsWith("/") ? BASE + u : u);

async function handle(res) {
  if (!res.ok) {
    let msg = `Request failed (${res.status})`;
    try {
      const j = await res.json();
      msg = j?.detail?.message || (typeof j?.detail === "string" ? j.detail : msg);
    } catch {}
    throw new Error(msg);
  }
  return res.json();
}

export const getHealth = () => fetch(`${BASE}/api/health`).then(handle);
export const getDatasetTypes = () => fetch(`${BASE}/api/dataset-types`).then(handle);
export const getJob = (id) => fetch(`${BASE}/api/jobs/${id}`).then(handle);

/** Upload both ZIPs with progress. Resolves to { job_id }. */
export function createJob(datasetType, reference, production, onProgress) {
  return new Promise((resolve, reject) => {
    const form = new FormData();
    form.append("dataset_type", datasetType);
    [].concat(reference).forEach((f) => form.append("reference", f));
    [].concat(production).forEach((f) => form.append("production", f));
    const xhr = new XMLHttpRequest();
    xhr.open("POST", `${BASE}/api/jobs`);
    xhr.upload.onprogress = (e) => e.lengthComputable && onProgress?.(Math.round((e.loaded / e.total) * 100));
    xhr.onload = () => {
      let body = {};
      try { body = JSON.parse(xhr.responseText); } catch {}
      if (xhr.status >= 200 && xhr.status < 300) return resolve(body);
      reject(new Error(body?.detail?.message || (typeof body?.detail === "string" ? body.detail : `Upload failed (${xhr.status})`)));
    };
    xhr.onerror = () => reject(new Error("Cannot reach the backend. Is it running?"));
    xhr.send(form);
  });
}

export const postFeedback = (jobId, rating, comment) =>
  fetch(`${BASE}/api/jobs/${jobId}/feedback`, { method: "POST", headers: { "Content-Type": "application/json" }, body: JSON.stringify({ rating, comment: comment || undefined }) }).then(handle);
