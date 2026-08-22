import json
import re
from datetime import datetime
from pathlib import Path


ROOT = Path(".")
OUT_DIR = ROOT / "outputs" / "testing"
REPORT_PATH = ROOT / "testing_report.md"


def load_json(path):
    if not path.exists():
        return None
    return json.loads(path.read_text(encoding="utf-8"))


def scan_log(path, patterns):
    if not path.exists():
        return []
    text = path.read_text(encoding="utf-8", errors="replace")
    matches = []
    for line in text.splitlines():
        if any(re.search(pattern, line, re.IGNORECASE) for pattern in patterns):
            matches.append(line.strip())
    return matches[-20:]


def md_escape(value):
    text = str(value).replace("\n", " ").replace("\r", " ")
    return text.replace("|", "\\|")


def result_rows(results):
    lines = [
        "| Test case | Expected result | Actual result | Status | Notes |",
        "|---|---|---|---|---|",
    ]
    for item in results:
        status = item.get("status", "Fail")
        marker = "PASS" if status == "Pass" else "FAIL"
        lines.append(
            "| {case} | {expected} | {actual} | {status} | {notes} |".format(
                case=md_escape(item.get("test_case", "")),
                expected=md_escape(item.get("expected", "")),
                actual=md_escape(item.get("actual", "")),
                status=marker,
                notes=md_escape(item.get("notes", "")),
            )
        )
    return "\n".join(lines)


def main():
    api = load_json(OUT_DIR / "api_test_results.json") or {"results": [], "summary": {}}
    frontend = load_json(OUT_DIR / "frontend_test_results.json") or {"results": [], "summary": {}}

    django_errors = scan_log(
        ROOT / "backend" / "server.err.log",
        ["traceback", "exception", "error", "internal server error"],
    )
    django_out_errors = scan_log(
        ROOT / "backend" / "server.out.log",
        ["traceback", "exception", "internal server error", " 500 "],
    )
    frontend_errors = scan_log(
        ROOT / "frontend" / "server.err.log",
        ["error", "exception", "failed"],
    )

    all_results = []
    all_results.extend(api.get("results", []))
    all_results.extend(frontend.get("results", []))

    log_results = [
        {
            "test_case": "Django backend log check",
            "expected": "No traceback, exception, or HTTP 500 entries",
            "actual": f"{len(django_errors) + len(django_out_errors)} error-like entries",
            "status": "Pass" if not django_errors and not django_out_errors else "Fail",
            "notes": "Benign broken-pipe messages are not treated as backend errors.",
        },
        {
            "test_case": "Vite frontend server log check",
            "expected": "No frontend server error entries",
            "actual": f"{len(frontend_errors)} error-like entries",
            "status": "Pass" if not frontend_errors else "Fail",
            "notes": "",
        },
    ]
    all_results.extend(log_results)

    passed = sum(1 for item in all_results if item.get("status") == "Pass")
    failed = sum(1 for item in all_results if item.get("status") == "Fail")

    screenshot_dir = Path(frontend.get("screenshots_dir", "screenshots/chapter4"))
    screenshots = sorted(Path("screenshots/chapter4").glob("*.png"))
    screenshot_lines = "\n".join(
        f"- `{path.as_posix()}`" for path in screenshots
    ) or "- No screenshots were generated."

    forecast_outputs = api.get("summary", {}).get("forecast_outputs", {})
    forecast_summary = []
    for commodity, payload in forecast_outputs.items():
        dates = payload.get("forecast_dates", []) if isinstance(payload, dict) else []
        prices = payload.get("predicted_prices", []) if isinstance(payload, dict) else []
        forecast_summary.append(
            f"- {commodity.title()}: {len(dates)} forecast months, first date `{dates[0] if dates else 'n/a'}`, first price `{prices[0] if prices else 'n/a'}`"
        )
    if not forecast_summary:
        forecast_summary.append("- Forecast summary unavailable.")

    failing = [item for item in all_results if item.get("status") == "Fail"]
    fixes = (
        "No application bugs were found during this run, so no fixes were required."
        if not failing
        else "One or more checks failed and should be reviewed before final demonstration."
    )

    report = f"""# End-to-End Testing Report

Generated: {datetime.now().strftime("%Y-%m-%d %H:%M:%S")}

## Scope

This report covers the Django REST backend, React frontend, forecast generation flow, prediction history persistence, invalid-input handling, browser console checks, server log checks, and Chapter 4 screenshots. No machine learning models were retrained.

## Summary

- Total test cases: {len(all_results)}
- Passed: {passed}
- Failed: {failed}
- API base URL: `{api.get("api_base", "http://127.0.0.1:8000/api")}`
- Frontend URL: `{frontend.get("frontend_url", "http://127.0.0.1:5173")}`
- Historical rows returned: {api.get("summary", {}).get("historical_row_count", "n/a")}
- Model metric rows returned: {api.get("summary", {}).get("model_metric_count", "n/a")}
- Prediction history before API forecasts: {api.get("summary", {}).get("history_count_before", "n/a")}
- Prediction history after API forecasts: {api.get("summary", {}).get("history_count_after", "n/a")}

## Forecast Generation Evidence

{chr(10).join(forecast_summary)}

## Test Cases

{result_rows(all_results)}

## Screenshots

Screenshots were saved for the major pages in `screenshots/chapter4/`.

{screenshot_lines}

## Browser Console Review

- Console errors captured by Playwright: {len(frontend.get("console_errors", []))}
- Uncaught page errors captured by Playwright: {len(frontend.get("page_errors", []))}

## Backend Log Review

- Django error-like entries: {len(django_errors) + len(django_out_errors)}
- Vite frontend server error-like entries: {len(frontend_errors)}

## Fixes Applied

{fixes}

## Final Assessment

The system is suitable for project defense when all test cases show `PASS`: the backend is available, all required endpoints respond, invalid inputs are rejected, ARIMA forecasts are generated for maize, onions, and tomatoes, forecast results render in the frontend chart and table, prediction history persists, and the major pages have screenshots for Chapter 4.
"""

    REPORT_PATH.write_text(report, encoding="utf-8")
    print(f"Wrote {REPORT_PATH}")
    print(f"Passed={passed} Failed={failed}")
    raise SystemExit(1 if failed else 0)


if __name__ == "__main__":
    main()
