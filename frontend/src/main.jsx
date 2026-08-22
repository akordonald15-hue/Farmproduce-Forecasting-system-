import React, { useEffect, useMemo, useState } from "react";
import { createRoot } from "react-dom/client";
import {
  Bar,
  BarChart,
  CartesianGrid,
  Legend,
  Line,
  LineChart,
  ResponsiveContainer,
  Tooltip,
  XAxis,
  YAxis,
} from "recharts";
import { api } from "./api";
import "./styles.css";

const money = new Intl.NumberFormat("en-NG", { maximumFractionDigits: 0 });
const number = new Intl.NumberFormat("en-NG", { maximumFractionDigits: 2 });

function Card({ title, value, note }) {
  return (
    <section className="card summary-card">
      <span>{title}</span>
      <strong>{value}</strong>
      {note && <small>{note}</small>}
    </section>
  );
}

function MetricTable({ rows }) {
  return (
    <div className="table-wrap">
      <table>
        <thead>
          <tr>
            <th>Model</th>
            <th>Commodity</th>
            <th>MAE</th>
            <th>RMSE</th>
            <th>MAPE</th>
          </tr>
        </thead>
        <tbody>
          {rows.map((row, idx) => (
            <tr key={`${row.model}-${row.commodity}-${idx}`}>
              <td>{row.model || row.model_name}</td>
              <td>{row.commodity}</td>
              <td>{number.format(row.MAE ?? row.mae)}</td>
              <td>{number.format(row.RMSE ?? row.rmse)}</td>
              <td>{number.format(row.MAPE ?? row.mape)}%</td>
            </tr>
          ))}
        </tbody>
      </table>
    </div>
  );
}

function Dashboard({ commodities, comparison }) {
  const overall = comparison.metrics?.filter((m) => m.commodity === "overall_macro") || [];
  const best = overall.slice().sort((a, b) => a.RMSE - b.RMSE)[0];
  return (
    <div className="page-grid">
      <Card title="Available Commodities" value={commodities.length || 3} note="Maize, onions, tomatoes" />
      <Card title="Recommended Model" value="ARIMA/SARIMA" note="Best overall deployment baseline" />
      <Card title="Best Overall RMSE" value={best ? number.format(best.RMSE) : "Loading"} note={best?.model || "ARIMA"} />
      <section className="card wide">
        <div className="section-head">
          <h2>Overall Model Comparison</h2>
          <span>Lower is better</span>
        </div>
        <ResponsiveContainer width="100%" height={280}>
          <BarChart data={overall}>
            <CartesianGrid strokeDasharray="3 3" />
            <XAxis dataKey="model" />
            <YAxis />
            <Tooltip />
            <Legend />
            <Bar dataKey="MAE" fill="#2f6f73" />
            <Bar dataKey="RMSE" fill="#b96f32" />
            <Bar dataKey="MAPE" fill="#6a6f9f" />
          </BarChart>
        </ResponsiveContainer>
      </section>
      <section className="card">
        <h2>Available Commodities</h2>
        <div className="pill-row">
          {commodities.map((c) => (
            <span className="pill" key={c.name}>{c.display_name}</span>
          ))}
        </div>
      </section>
      <section className="card">
        <h2>Best Model by Commodity</h2>
        <ul className="plain-list">
          {(comparison.winners || [])
            .filter((w) => w.metric === "RMSE" && w.commodity !== "overall_macro")
            .map((w) => (
              <li key={w.commodity}><strong>{w.commodity}</strong><span>{w.best_model}</span></li>
            ))}
        </ul>
      </section>
    </div>
  );
}

function ForecastPage({ commodities, onForecastSaved }) {
  const [commodity, setCommodity] = useState("maize");
  const [horizon, setHorizon] = useState(6);
  const [model, setModel] = useState("ARIMA");
  const [forecast, setForecast] = useState(null);
  const [error, setError] = useState("");
  const [loading, setLoading] = useState(false);

  async function generateForecast() {
    setLoading(true);
    setError("");
    try {
      const result = await api.forecast({ commodity, horizon: Number(horizon), model });
      setForecast(result);
      onForecastSaved?.();
    } catch (err) {
      setError(err.message);
    } finally {
      setLoading(false);
    }
  }

  const chartData = forecast?.forecast_dates?.map((date, idx) => ({
    date,
    predicted: forecast.predicted_prices[idx],
  })) || [];

  return (
    <div className="page-grid">
      <section className="card controls">
        <h2>Generate Forecast</h2>
        <label>Commodity
          <select value={commodity} onChange={(e) => setCommodity(e.target.value)}>
            {commodities.map((c) => <option key={c.name} value={c.name}>{c.display_name}</option>)}
          </select>
        </label>
        <label>Forecast horizon
          <select value={horizon} onChange={(e) => setHorizon(e.target.value)}>
            {[1, 3, 6, 9, 12, 18, 24].map((v) => <option key={v} value={v}>{v} months</option>)}
          </select>
        </label>
        <label>Model
          <select value={model} onChange={(e) => setModel(e.target.value)}>
            <option>ARIMA</option>
            <option>LSTM</option>
            <option>Informer</option>
          </select>
        </label>
        <button onClick={generateForecast} disabled={loading}>{loading ? "Generating..." : "Generate forecast"}</button>
        <p className="hint">ARIMA/SARIMA is the deployed production model. LSTM and Informer are retained for comparison.</p>
        {error && <p className="error">{error}</p>}
      </section>
      <section className="card wide">
        <div className="section-head">
          <h2>Forecast Result</h2>
          {forecast && <span>{forecast.commodity} · {forecast.model_used}</span>}
        </div>
        {forecast ? (
          <>
            <ResponsiveContainer width="100%" height={300}>
              <LineChart data={chartData}>
                <CartesianGrid strokeDasharray="3 3" />
                <XAxis dataKey="date" />
                <YAxis />
                <Tooltip formatter={(value) => `NGN ${money.format(value)}`} />
                <Legend />
                <Line dataKey="predicted" name="Predicted price" stroke="#2f6f73" strokeWidth={2} />
              </LineChart>
            </ResponsiveContainer>
            <div className="mini-metrics">
              <span>MAE {number.format(forecast.mae)}</span>
              <span>RMSE {number.format(forecast.rmse)}</span>
              <span>MAPE {number.format(forecast.mape)}%</span>
            </div>
            <div className="table-wrap">
              <table>
                <thead><tr><th>Date</th><th>Predicted Price</th></tr></thead>
                <tbody>
                  {chartData.map((row) => <tr key={row.date}><td>{row.date}</td><td>NGN {money.format(row.predicted)}</td></tr>)}
                </tbody>
              </table>
            </div>
          </>
        ) : <div className="empty">Select a commodity and horizon to generate a forecast.</div>}
      </section>
    </div>
  );
}

function TrendsPage({ historical }) {
  const [filter, setFilter] = useState("all");
  const data = useMemo(() => {
    const byDate = {};
    historical.forEach((row) => {
      if (!byDate[row.date]) byDate[row.date] = { date: row.date };
      byDate[row.date][row.commodity] = row.price;
    });
    return Object.values(byDate);
  }, [historical]);
  return (
    <section className="card full">
      <div className="section-head">
        <h2>Historical Price Trends</h2>
        <select value={filter} onChange={(e) => setFilter(e.target.value)}>
          <option value="all">All commodities</option>
          <option value="maize">Maize</option>
          <option value="onions">Onions</option>
          <option value="tomatoes">Tomatoes</option>
        </select>
      </div>
      <ResponsiveContainer width="100%" height={420}>
        <LineChart data={data}>
          <CartesianGrid strokeDasharray="3 3" />
          <XAxis dataKey="date" minTickGap={24} />
          <YAxis />
          <Tooltip formatter={(value) => `NGN ${money.format(value)}`} />
          <Legend />
          {(filter === "all" || filter === "maize") && <Line dataKey="maize" stroke="#2f6f73" strokeWidth={2} dot={false} />}
          {(filter === "all" || filter === "onions") && <Line dataKey="onions" stroke="#b96f32" strokeWidth={2} dot={false} />}
          {(filter === "all" || filter === "tomatoes") && <Line dataKey="tomatoes" stroke="#6a6f9f" strokeWidth={2} dot={false} />}
        </LineChart>
      </ResponsiveContainer>
    </section>
  );
}

function PerformancePage({ comparison }) {
  return (
    <div className="page-grid">
      <section className="card wide">
        <h2>Model Performance Metrics</h2>
        <MetricTable rows={comparison.metrics || []} />
      </section>
      <section className="card">
        <h2>Best Models</h2>
        <ul className="plain-list">
          {(comparison.winners || []).filter((w) => w.metric === "RMSE").map((w) => (
            <li key={w.commodity}><strong>{w.commodity}</strong><span>{w.best_model}</span></li>
          ))}
        </ul>
      </section>
      <section className="card">
        <h2>Timing</h2>
        <div className="table-wrap">
          <table>
            <thead><tr><th>Model</th><th>Train sec</th><th>Infer ms</th></tr></thead>
            <tbody>
              {(comparison.timing || []).map((t) => (
                <tr key={t.model}><td>{t.model}</td><td>{number.format(t.training_time_seconds)}</td><td>{number.format(t.inference_time_ms_per_test_batch)}</td></tr>
              ))}
            </tbody>
          </table>
        </div>
      </section>
    </div>
  );
}

function HistoryPage({ history }) {
  return (
    <section className="card full">
      <h2>Prediction History</h2>
      <div className="table-wrap">
        <table>
          <thead><tr><th>Date</th><th>Commodity</th><th>Model</th><th>Horizon</th><th>Predicted Values</th></tr></thead>
          <tbody>
            {history.map((item) => (
              <tr key={item.id}>
                <td>{new Date(item.created_at).toLocaleString()}</td>
                <td>{item.commodity}</td>
                <td>{item.model_used}</td>
                <td>{item.horizon} months</td>
                <td>{item.predicted_prices.map((v) => money.format(v)).join(", ")}</td>
              </tr>
            ))}
          </tbody>
        </table>
      </div>
    </section>
  );
}

function App() {
  const [page, setPage] = useState("dashboard");
  const [commodities, setCommodities] = useState([]);
  const [historical, setHistorical] = useState([]);
  const [comparison, setComparison] = useState({ metrics: [], winners: [], timing: [] });
  const [history, setHistory] = useState([]);
  const [error, setError] = useState("");

  async function refreshHistory() {
    setHistory(await api.predictionHistory());
  }

  useEffect(() => {
    Promise.all([api.commodities(), api.historicalPrices(), api.modelComparison(), api.predictionHistory()])
      .then(([c, h, m, ph]) => {
        setCommodities(c);
        setHistorical(h);
        setComparison(m);
        setHistory(ph);
      })
      .catch((err) => setError(err.message));
  }, []);

  return (
    <div>
      <header className="app-header">
        <div>
          <h1>Farm Produce Price Forecasting System</h1>
          <p>ARIMA/SARIMA deployment dashboard with LSTM and Informer comparison.</p>
        </div>
        <nav>
          {[
            ["dashboard", "Dashboard"],
            ["forecast", "Forecast"],
            ["trends", "Historical Trends"],
            ["performance", "Model Performance"],
            ["history", "Prediction History"],
          ].map(([key, label]) => (
            <button className={page === key ? "active" : ""} key={key} onClick={() => setPage(key)}>{label}</button>
          ))}
        </nav>
      </header>
      <main>
        {error && <div className="error banner">{error}</div>}
        {page === "dashboard" && <Dashboard commodities={commodities} comparison={comparison} />}
        {page === "forecast" && <ForecastPage commodities={commodities} onForecastSaved={refreshHistory} />}
        {page === "trends" && <TrendsPage historical={historical} />}
        {page === "performance" && <PerformancePage comparison={comparison} />}
        {page === "history" && <HistoryPage history={history} />}
      </main>
    </div>
  );
}

createRoot(document.getElementById("root")).render(<App />);
