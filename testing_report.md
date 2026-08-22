# End-to-End Testing Report

Generated: 2026-07-03 21:25:48

## Scope

This report covers the Django REST backend, React frontend, forecast generation flow, prediction history persistence, invalid-input handling, browser console checks, server log checks, and Chapter 4 screenshots. No machine learning models were retrained.

## Summary

- Total test cases: 25
- Passed: 25
- Failed: 0
- API base URL: `http://127.0.0.1:8000/api`
- Frontend URL: `http://127.0.0.1:5173`
- Historical rows returned: 192
- Model metric rows returned: 12
- Prediction history before API forecasts: 3
- Prediction history after API forecasts: 6

## Forecast Generation Evidence

- Maize: 3 forecast months, first date `2026-05-15`, first price `1753.0`
- Onions: 3 forecast months, first date `2026-05-15`, first price `377.98`
- Tomatoes: 3 forecast months, first date `2026-05-15`, first price `286.8`

## Test Cases

| Test case | Expected result | Actual result | Status | Notes |
|---|---|---|---|---|
| Backend health endpoint | HTTP 200 with status ok | HTTP 200, 81.38 ms | PASS |  |
| List commodities endpoint | HTTP 200 with maize, onions, and tomatoes | HTTP 200, 48.85 ms | PASS | Checks available commodity names used by the frontend dropdown. |
| Historical prices endpoint | HTTP 200 with historical rows for all commodities | HTTP 200, 108.0 ms | PASS |  |
| Model metrics endpoint | HTTP 200 with saved ARIMA, LSTM, and Informer metrics | HTTP 200, 37.36 ms | PASS |  |
| Model comparison endpoint | HTTP 200 with metrics, winners, and timing arrays | HTTP 200, 153.17 ms | PASS |  |
| Prediction history endpoint before forecast run | HTTP 200 with prediction history array | HTTP 200, 130.29 ms | PASS |  |
| Generate maize forecast | HTTP 201 with 3 forecast dates and 3 predicted prices | HTTP 201, 687.52 ms | PASS |  |
| Generate onions forecast | HTTP 201 with 3 forecast dates and 3 predicted prices | HTTP 201, 825.27 ms | PASS |  |
| Generate tomatoes forecast | HTTP 201 with 3 forecast dates and 3 predicted prices | HTTP 201, 778.69 ms | PASS |  |
| Prediction history endpoint after forecast run | HTTP 200 with at least three new forecast records | HTTP 200, 58.79 ms | PASS | History count before: 3. |
| Invalid commodity rejected | HTTP 400 validation error | HTTP 400, 100.02 ms | PASS | Invalid inputs should fail before model execution. |
| Empty forecast horizon rejected | HTTP 400 validation error | HTTP 400, 67.89 ms | PASS | Invalid inputs should fail before model execution. |
| Negative forecast horizon rejected | HTTP 400 validation error | HTTP 400, 45.7 ms | PASS | Invalid inputs should fail before model execution. |
| Unsupported model rejected | HTTP 400 validation error | HTTP 400, 28.79 ms | PASS | Invalid inputs should fail before model execution. |
| Frontend loads dashboard | Dashboard page renders title, summary cards, and comparison table | Dashboard title and summary content visible | PASS |  |
| Forecast page loads | Forecast controls and empty result state are visible | Forecast controls visible | PASS |  |
| Frontend maize forecast chart and table | Forecast result chart appears and table contains at least three forecast rows | rows=3, charts=2 | PASS | Generated from the React Forecast page using ARIMA. |
| Frontend onions forecast chart and table | Forecast result chart appears and table contains at least three forecast rows | rows=3, charts=2 | PASS | Generated from the React Forecast page using ARIMA. |
| Frontend tomatoes forecast chart and table | Forecast result chart appears and table contains at least three forecast rows | rows=3, charts=2 | PASS | Generated from the React Forecast page using ARIMA. |
| Historical Trends page loads | Historical price chart and commodity filter are visible | Historical chart checked | PASS |  |
| Model Performance page loads | ARIMA, LSTM, Informer comparison charts and table are visible | Performance view checked | PASS |  |
| Prediction History page loads saved forecasts | History table shows generated forecasts | history rows=15 | PASS | Confirms forecasts generated in the UI were saved and retrieved. |
| Browser console error check | No console errors or uncaught page errors | consoleErrors=0, pageErrors=0 | PASS |  |
| Django backend log check | No traceback, exception, or HTTP 500 entries | 0 error-like entries | PASS | Benign broken-pipe messages are not treated as backend errors. |
| Vite frontend server log check | No frontend server error entries | 0 error-like entries | PASS |  |

## Screenshots

Screenshots were saved for the major pages in `screenshots/chapter4/`.

- `screenshots/chapter4/01-dashboard.png`
- `screenshots/chapter4/02-forecast-maize.png`
- `screenshots/chapter4/02-forecast-onions.png`
- `screenshots/chapter4/02-forecast-tomatoes.png`
- `screenshots/chapter4/03-historical-trends.png`
- `screenshots/chapter4/04-model-performance.png`
- `screenshots/chapter4/05-prediction-history.png`

## Browser Console Review

- Console errors captured by Playwright: 0
- Uncaught page errors captured by Playwright: 0

## Backend Log Review

- Django error-like entries: 0
- Vite frontend server error-like entries: 0

## Fixes Applied

No application bugs were found during this run, so no fixes were required.

## Final Assessment

The system is suitable for project defense when all test cases show `PASS`: the backend is available, all required endpoints respond, invalid inputs are rejected, ARIMA forecasts are generated for maize, onions, and tomatoes, forecast results render in the frontend chart and table, prediction history persists, and the major pages have screenshots for Chapter 4.
