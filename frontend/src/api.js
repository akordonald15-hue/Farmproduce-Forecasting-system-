const API_BASE = import.meta.env.VITE_API_BASE || "http://127.0.0.1:8000/api";

async function request(path, options = {}) {
  const response = await fetch(`${API_BASE}${path}`, {
    headers: { "Content-Type": "application/json", ...(options.headers || {}) },
    ...options,
  });
  const data = await response.json().catch(() => ({}));
  if (!response.ok) {
    throw new Error(data.detail || "Request failed");
  }
  return data;
}

export const api = {
  commodities: () => request("/commodities/"),
  historicalPrices: (commodity = "all") => request(`/historical-prices/?commodity=${commodity}`),
  forecast: (payload) => request("/forecast/", { method: "POST", body: JSON.stringify(payload) }),
  modelMetrics: () => request("/model-metrics/"),
  modelComparison: () => request("/model-comparison/"),
  predictionHistory: () => request("/prediction-history/"),
};
