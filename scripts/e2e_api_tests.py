import json
import time
from datetime import datetime, timezone
from pathlib import Path
from urllib.error import HTTPError, URLError
from urllib.parse import urlencode
from urllib.request import Request, urlopen


API_BASE = "http://127.0.0.1:8000/api"
OUT_DIR = Path("outputs/testing")
OUT_DIR.mkdir(parents=True, exist_ok=True)


def request(method, path, payload=None, query=None, timeout=60):
    url = f"{API_BASE}{path}"
    if query:
        url = f"{url}?{urlencode(query)}"
    body = None
    headers = {"Content-Type": "application/json"}
    if payload is not None:
        body = json.dumps(payload).encode("utf-8")
    start = time.perf_counter()
    req = Request(url, data=body, headers=headers, method=method)
    try:
        with urlopen(req, timeout=timeout) as response:
            text = response.read().decode("utf-8")
            elapsed_ms = round((time.perf_counter() - start) * 1000, 2)
            return {
                "ok": 200 <= response.status < 300,
                "status": response.status,
                "elapsed_ms": elapsed_ms,
                "body": json.loads(text) if text else None,
            }
    except HTTPError as exc:
        text = exc.read().decode("utf-8")
        elapsed_ms = round((time.perf_counter() - start) * 1000, 2)
        try:
            body_json = json.loads(text) if text else None
        except json.JSONDecodeError:
            body_json = {"raw": text}
        return {
            "ok": False,
            "status": exc.code,
            "elapsed_ms": elapsed_ms,
            "body": body_json,
        }
    except URLError as exc:
        elapsed_ms = round((time.perf_counter() - start) * 1000, 2)
        return {
            "ok": False,
            "status": None,
            "elapsed_ms": elapsed_ms,
            "body": {"error": str(exc.reason)},
        }


def add_result(results, name, expected, response, pass_check, notes=""):
    status = "Pass" if pass_check(response) else "Fail"
    results.append(
        {
            "test_case": name,
            "expected": expected,
            "actual": f"HTTP {response['status']}, {response['elapsed_ms']} ms",
            "status": status,
            "notes": notes,
            "response_body": response["body"],
        }
    )
    return response


def main():
    results = []

    add_result(
        results,
        "Backend health endpoint",
        "HTTP 200 with status ok",
        request("GET", "/health/"),
        lambda r: r["status"] == 200 and r["body"].get("status") == "ok",
    )

    commodities = add_result(
        results,
        "List commodities endpoint",
        "HTTP 200 with maize, onions, and tomatoes",
        request("GET", "/commodities/"),
        lambda r: r["status"] == 200
        and {item["name"] for item in r["body"]} == {"maize", "onions", "tomatoes"},
        "Checks available commodity names used by the frontend dropdown.",
    )

    historical = add_result(
        results,
        "Historical prices endpoint",
        "HTTP 200 with historical rows for all commodities",
        request("GET", "/historical-prices/", query={"commodity": "all"}),
        lambda r: r["status"] == 200 and isinstance(r["body"], list) and len(r["body"]) >= 192,
    )

    model_metrics = add_result(
        results,
        "Model metrics endpoint",
        "HTTP 200 with saved ARIMA, LSTM, and Informer metrics",
        request("GET", "/model-metrics/"),
        lambda r: r["status"] == 200
        and {"ARIMA", "LSTM", "Informer"}.issubset({item["model_name"] for item in r["body"]}),
    )

    comparison = add_result(
        results,
        "Model comparison endpoint",
        "HTTP 200 with metrics, winners, and timing arrays",
        request("GET", "/model-comparison/"),
        lambda r: r["status"] == 200
        and all(key in r["body"] for key in ["metrics", "winners", "timing"])
        and len(r["body"]["metrics"]) > 0,
    )

    history_before = request("GET", "/prediction-history/")
    add_result(
        results,
        "Prediction history endpoint before forecast run",
        "HTTP 200 with prediction history array",
        history_before,
        lambda r: r["status"] == 200 and isinstance(r["body"], list),
    )
    history_count_before = len(history_before["body"]) if isinstance(history_before["body"], list) else 0

    forecast_outputs = {}
    for commodity in ["maize", "onions", "tomatoes"]:
        response = request(
            "POST",
            "/forecast/",
            payload={"commodity": commodity, "horizon": 3, "model": "ARIMA"},
            timeout=120,
        )
        forecast_outputs[commodity] = response["body"]
        add_result(
            results,
            f"Generate {commodity} forecast",
            "HTTP 201 with 3 forecast dates and 3 predicted prices",
            response,
            lambda r: r["status"] == 201
            and r["body"].get("commodity") == commodity
            and r["body"].get("model_used") == "ARIMA"
            and len(r["body"].get("forecast_dates", [])) == 3
            and len(r["body"].get("predicted_prices", [])) == 3,
        )

    history_after = add_result(
        results,
        "Prediction history endpoint after forecast run",
        "HTTP 200 with at least three new forecast records",
        request("GET", "/prediction-history/"),
        lambda r: r["status"] == 200
        and isinstance(r["body"], list)
        and len(r["body"]) >= history_count_before + 3,
        f"History count before: {history_count_before}.",
    )

    invalid_cases = [
        (
            "Invalid commodity rejected",
            {"commodity": "cassava", "horizon": 3, "model": "ARIMA"},
            "HTTP 400 validation error",
        ),
        (
            "Empty forecast horizon rejected",
            {"commodity": "maize", "horizon": "", "model": "ARIMA"},
            "HTTP 400 validation error",
        ),
        (
            "Negative forecast horizon rejected",
            {"commodity": "maize", "horizon": -2, "model": "ARIMA"},
            "HTTP 400 validation error",
        ),
        (
            "Unsupported model rejected",
            {"commodity": "maize", "horizon": 3, "model": "XGBoost"},
            "HTTP 400 validation error",
        ),
    ]
    for name, payload, expected in invalid_cases:
        add_result(
            results,
            name,
            expected,
            request("POST", "/forecast/", payload=payload),
            lambda r: r["status"] == 400,
            "Invalid inputs should fail before model execution.",
        )

    artifact = {
        "generated_at": datetime.now(timezone.utc).isoformat(),
        "api_base": API_BASE,
        "results": results,
        "summary": {
            "total": len(results),
            "passed": sum(1 for item in results if item["status"] == "Pass"),
            "failed": sum(1 for item in results if item["status"] == "Fail"),
            "history_count_before": history_count_before,
            "history_count_after": len(history_after["body"]) if isinstance(history_after["body"], list) else None,
            "forecast_outputs": forecast_outputs,
            "commodity_count": len(commodities["body"]) if isinstance(commodities["body"], list) else None,
            "historical_row_count": len(historical["body"]) if isinstance(historical["body"], list) else None,
            "model_metric_count": len(model_metrics["body"]) if isinstance(model_metrics["body"], list) else None,
            "comparison_metric_count": len(comparison["body"].get("metrics", [])) if isinstance(comparison["body"], dict) else None,
        },
    }

    output_path = OUT_DIR / "api_test_results.json"
    output_path.write_text(json.dumps(artifact, indent=2), encoding="utf-8")
    print(json.dumps(artifact["summary"], indent=2))
    raise SystemExit(1 if artifact["summary"]["failed"] else 0)


if __name__ == "__main__":
    main()
