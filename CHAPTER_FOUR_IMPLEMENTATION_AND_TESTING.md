# CHAPTER FOUR

# IMPLEMENTATION AND TESTING

## 4.1 System Development

This chapter presents the implementation and testing of the Farm Produce Price Forecasting System. The system was developed to provide a practical forecasting platform for selected farm produce prices, specifically maize, onions, and tomatoes. The implementation phase transformed the earlier analysis, data preparation, feature engineering, and model development activities into a usable web-based forecasting system.

The final system consists of a machine learning forecasting layer, a backend application programming interface, a database layer, and a frontend dashboard. The backend was implemented using Django and Django REST Framework, while the frontend was implemented using React. The development database used for this project was SQLite because it is lightweight, easy to configure, and suitable for academic demonstration and local development. The charts and visualizations on the frontend were implemented using Recharts.

The forecasting component was developed after comparing three different model families: ARIMA/SARIMA, LSTM, and Informer Transformer. Although LSTM performed best for tomato prices and Informer performed best for onion prices, ARIMA/SARIMA was selected as the default deployment model because it achieved the best overall performance across the three commodities. The trained ARIMA/SARIMA model artifacts were saved and later loaded by the backend during forecast generation. The web application does not retrain models; it only loads already trained models and saved results.

The system was developed incrementally. The first stage involved verifying the cleaned dataset, confirming the date range, checking for missing values, duplicates, invalid prices, inconsistent date formats, and outliers. The second stage enriched the dataset with weather, economic, fuel, food price, and seasonal variables. The third stage involved exploratory data analysis to understand trends, seasonality, correlation, and anomalies. The fourth stage created time-series forecasting features such as lag variables, rolling averages, rolling standard deviations, percentage changes, momentum features, and cyclical month encodings. The fifth stage trained and compared ARIMA/SARIMA, LSTM, and Informer models. The final stage implemented the web application and tested it end to end.

The overall development process followed a modular design. Each major task was separated into a clear module or artifact. Data preparation was handled separately from model training, and model training was separated from deployment. This approach improved maintainability because changes to the frontend, backend, or model artifacts can be made independently without rewriting the whole system.

### 4.1.1 Overall System Architecture

The architecture of the system is made up of four main layers:

1. Data and model artifact layer.
2. Backend API layer.
3. Database layer.
4. Frontend presentation layer.

The data and model artifact layer contains the processed datasets, trained models, model metrics, predictions, and reports. The backend API layer provides endpoints for commodities, historical prices, forecast generation, model metrics, model comparison, and prediction history. The database layer stores historical prices, commodities, forecast results, model metrics, and user prediction history. The frontend layer provides the interactive dashboard that allows users to select a commodity, select a forecast horizon, generate forecasts, view charts, and inspect model performance.

The implemented system uses the following workflow:

1. The user opens the React frontend dashboard.
2. The frontend requests commodity, historical price, model metric, and comparison data from the Django REST API.
3. The user selects a commodity and forecast horizon on the Forecast page.
4. The frontend sends the selected commodity, horizon, and model choice to the backend forecast endpoint.
5. The backend validates the request.
6. The backend loads the saved ARIMA/SARIMA model artifact.
7. The model generates future monthly price forecasts.
8. The backend saves the forecast result and prediction history in SQLite.
9. The backend returns the forecast dates, predicted prices, model used, and error metrics to the frontend.
10. The frontend displays the forecast in a chart and table.

### 4.1.2 Development Tools and Technologies

The project was implemented using the following technologies:

| Category | Technology | Purpose |
|---|---|---|
| Programming language | Python | Data processing, model training, backend development |
| Programming language | JavaScript | Frontend application development |
| Backend framework | Django | Server-side application framework |
| API framework | Django REST Framework | REST API development |
| API documentation | drf-spectacular | OpenAPI schema and API documentation |
| Frontend framework | React | User interface development |
| Frontend build tool | Vite | Development server and frontend build |
| Chart library | Recharts | Forecast and historical price charts |
| Development database | SQLite | Local database storage |
| Data processing | pandas, NumPy | Data loading, cleaning, merging, and transformation |
| Statistical modeling | statsmodels | ARIMA/SARIMA training and forecasting |
| Deep learning | PyTorch | LSTM and Informer model training |
| Machine learning utilities | scikit-learn | Feature importance and evaluation support |
| Visualization | matplotlib, seaborn | EDA and model evaluation plots |
| Browser testing | Playwright | End-to-end frontend testing |

The main system folders are:

| Folder | Description |
|---|---|
| `backend/` | Django REST API implementation |
| `frontend/` | React frontend dashboard |
| `outputs/` | Saved models, predictions, metrics, plots, and reports |
| `screenshots/` | Screenshots used for Chapter Four documentation |
| `external/` | External Informer implementation used during model training |

## 4.2 System Implementation

This section explains how the system was built, including the modules, functionalities, database implementation, backend implementation, frontend implementation, and system workflows.

### 4.2.1 Dataset and Model Implementation

The original cleaned dataset used for the project was `processed_nigeria_agro_data_2021_2026.csv`. It contained monthly observations from January 2021 to April 2026 and included the following columns:

| Column | Description |
|---|---|
| `date` | Monthly observation date |
| `maize_price_ngn` | Maize price in Nigerian Naira |
| `onions_price_ngn` | Onion price in Nigerian Naira |
| `tomatoes_price_ngn` | Tomato price in Nigerian Naira |

The original dataset had 64 rows and 4 columns. The data audit confirmed that it had no missing values, no duplicate rows, no duplicate dates, no negative prices, and no inconsistent date formats. The commodity prices were preserved unchanged throughout the project.

The dataset was enriched into `enhanced_farm_prices_dataset.csv`, which had 64 rows and 28 columns. Additional variables were added from external data sources. The added variables included:

- Average temperature.
- Rainfall.
- Relative humidity.
- Inflation rate.
- Food inflation.
- Official USD/NGN exchange rate.
- PMS petrol price.
- World Bank food price index.
- Month and year features.
- Rainy season indicator.
- Planting season indicator.
- Harvest season indicator.
- Cyclical month encodings.

The enriched dataset was then used to create three model-specific datasets:

| Dataset | Shape | Purpose |
|---|---:|---|
| `arima_dataset.csv` | 51 rows x 106 columns | Dataset for ARIMA/SARIMAX modeling |
| `lstm_dataset.csv` | 51 rows x 107 columns | Dataset for LSTM sequence modeling |
| `informer_dataset.csv` | 153 rows x 90 columns | Long-format panel dataset for Informer Transformer |

The chronological split used for model development was:

| Split | Start Date | End Date | Rows |
|---|---|---|---:|
| Training | 2022-02-15 | 2024-12-15 | 35 |
| Validation | 2025-01-15 | 2025-08-15 | 8 |
| Testing | 2025-09-15 | 2026-04-15 | 8 |

The Informer dataset had more rows because it was converted to long format, with one row for each date and commodity.

### 4.2.2 Forecasting Model Implementation

Three forecasting models were implemented and evaluated:

1. ARIMA/SARIMA.
2. LSTM.
3. Informer Transformer.

The ARIMA/SARIMA model was implemented using `statsmodels`. Separate ARIMA/SARIMA models were trained for maize, onions, and tomatoes. The validation set was used for parameter selection, and the test set was used only for final evaluation. The selected ARIMA/SARIMA configurations were:

| Commodity | ARIMA Order | Seasonal Order | Transformation | Exogenous Features |
|---|---|---|---|---|
| Maize | `(1,1,0)` | `(0,0,0,12)` | Log | None |
| Onions | `(0,1,0)` | `(0,0,0,12)` | Log | Calendar features |
| Tomatoes | `(1,0,1)` | `(1,0,0,12)` | Log | Calendar features |

The LSTM model was implemented in PyTorch as a multi-output model that predicted maize, onion, and tomato prices together. The best LSTM configuration used a 3-month lookback window, 32 hidden units, 2 layers, dropout of 0.2, learning rate of 0.003, and early stopping. The LSTM performed best for tomato forecasting.

The Informer model was trained using an existing PyTorch implementation from `zhouhaoyi/Informer2020`. The Informer was not implemented from scratch. It used ProbSparse attention and an encoder-decoder sequence forecasting structure. The best Informer configuration used a sequence length of 6 months, label length of 3 months, prediction length of 1 month, model dimension of 16, and 2 attention heads. The Informer performed best for onion forecasting.

Although the three models were trained and compared, ARIMA/SARIMA was selected as the deployed model because it had the best overall macro-average performance.

### 4.2.3 Backend Implementation

The backend was implemented with Django and Django REST Framework. It is located in the `backend/` folder. The backend provides the API used by the React frontend.

The backend contains the following important modules:

| File/Module | Purpose |
|---|---|
| `backend/farm_api/settings.py` | Django project settings |
| `backend/forecast/models.py` | Database models |
| `backend/forecast/serializers.py` | Request and response serializers |
| `backend/forecast/views.py` | API endpoint logic |
| `backend/forecast/services.py` | Forecast generation service |
| `backend/forecast/urls.py` | API route definitions |
| `backend/forecast/management/commands/seed_data.py` | Database seeding command |

The API documentation is available through drf-spectacular. The documentation endpoint is:

`http://127.0.0.1:8000/api/docs/`

The backend provides the following API endpoints:

| Method | Endpoint | Functionality |
|---|---|---|
| GET | `/api/health/` | Checks backend availability |
| GET | `/api/commodities/` | Lists available commodities |
| GET | `/api/historical-prices/` | Returns historical price records |
| POST | `/api/forecast/` | Generates future price forecasts |
| GET | `/api/model-metrics/` | Returns saved model metrics |
| GET | `/api/model-comparison/` | Returns model comparison data |
| GET | `/api/prediction-history/` | Retrieves previous prediction history |
| GET | `/api/docs/` | Displays API documentation |

The forecast endpoint accepts the following request body:

```json
{
  "commodity": "maize",
  "horizon": 3,
  "model": "ARIMA"
}
```

The endpoint returns:

- Commodity name.
- Forecast dates.
- Predicted prices.
- Model used.
- MAE.
- RMSE.
- MAPE.

Only ARIMA/SARIMA is used for deployed future forecasts. LSTM and Informer are kept for model comparison and academic evaluation.

### 4.2.4 Database Implementation

SQLite was used as the development database. The database file is located at:

`backend/db.sqlite3`

The following database models were implemented:

| Model | Description |
|---|---|
| `Commodity` | Stores commodity names and display labels |
| `HistoricalPrice` | Stores monthly historical prices for each commodity |
| `ForecastResult` | Stores generated forecast results |
| `ModelMetric` | Stores model performance metrics |
| `PredictionHistory` | Stores previous user forecast requests and outputs |

The `Commodity` table stores the available commodities: maize, onions, and tomatoes. The `HistoricalPrice` table stores the original historical prices after seeding from the enhanced dataset. Since the dataset contains 64 monthly observations and 3 commodities, 192 historical price records are stored. The `ModelMetric` table stores the MAE, RMSE, MAPE, training time, and inference time for ARIMA, LSTM, and Informer. The `PredictionHistory` table stores forecasts generated by users through the application.

SQLite was selected because it is suitable for local development and demonstration. For a full production deployment, PostgreSQL would be recommended because it provides better scalability, concurrency handling, and database administration features.

### 4.2.5 Frontend Implementation

The frontend was implemented using React and Vite. It is located in the `frontend/` folder. The frontend communicates with the Django backend using API requests defined in `frontend/src/api.js`.

The main frontend file is:

`frontend/src/main.jsx`

The styling file is:

`frontend/src/styles.css`

The frontend has five major pages:

| Page | Description |
|---|---|
| Dashboard | Displays summary cards, available commodities, recommended model, and model comparison |
| Forecast | Allows users to generate forecasts by selecting commodity and horizon |
| Historical Trends | Displays historical price trends for maize, onions, and tomatoes |
| Model Performance | Shows model metrics and best model by commodity |
| Prediction History | Displays previously generated forecasts |

The frontend was designed to be simple, academic, and suitable for demonstration. It uses charts, cards, tables, and filters to present the system output clearly.

### 4.2.6 System Functionalities

The implemented system provides the following functionalities:

1. Display available commodities.
2. Display historical price data.
3. Generate future price forecasts.
4. Display forecast output in chart form.
5. Display forecast output in table form.
6. Show model performance metrics.
7. Compare ARIMA, LSTM, and Informer.
8. Save forecast results to prediction history.
9. Retrieve previous prediction history.
10. Reject invalid user inputs such as wrong commodity names and invalid forecast horizons.

### 4.2.7 User Interface and Workflow Screenshots

The screenshots below show the implemented system pages and workflows.

**Figure 4.1: Dashboard Page**

![Dashboard Page](screenshots/chapter4/01-dashboard.png)

The dashboard provides a summary of the forecasting system. It displays the recommended deployment model, available commodities, and an overall model comparison.

**Figure 4.2: Forecast Page Showing Maize Forecast**

![Maize Forecast](screenshots/chapter4/02-forecast-maize.png)

The forecast page allows the user to select a commodity, select a forecast horizon, and generate a forecast. The forecast result is displayed using both a line chart and a table.

**Figure 4.3: Forecast Page Showing Onion Forecast**

![Onion Forecast](screenshots/chapter4/02-forecast-onions.png)

This figure shows the onion forecast workflow. The same page layout is used for all commodities.

**Figure 4.4: Forecast Page Showing Tomato Forecast**

![Tomato Forecast](screenshots/chapter4/02-forecast-tomatoes.png)

This figure shows the tomato forecast output generated by the deployed ARIMA/SARIMA model.

**Figure 4.5: Historical Trends Page**

![Historical Trends](screenshots/chapter4/03-historical-trends.png)

The historical trends page displays the historical monthly price movements for maize, onions, and tomatoes.

**Figure 4.6: Model Performance Page**

![Model Performance](screenshots/chapter4/04-model-performance.png)

The model performance page compares ARIMA/SARIMA, LSTM, and Informer using MAE, RMSE, and MAPE. It also identifies the best model for each commodity.

**Figure 4.7: Prediction History Page**

![Prediction History](screenshots/chapter4/05-prediction-history.png)

The prediction history page displays previously generated forecasts. This confirms that forecast results are saved and can be retrieved later.

## 4.3 Testing Strategies

Testing was carried out to verify that the implemented system met its functional and non-functional requirements. The testing process covered the backend API, frontend pages, forecast generation workflow, validation logic, prediction history persistence, model metric retrieval, browser console, and backend logs.

The testing strategies used were:

1. Unit testing.
2. Integration testing.
3. User Acceptance Testing.

### 4.3.1 Unit Testing

Unit testing focused on testing individual system components in isolation or as narrowly as possible. The aim was to confirm that each component performed its expected function before being combined with other modules.

The following components were tested at unit or component level:

| Component | Unit/Component Test Focus |
|---|---|
| Commodity endpoint | Confirmed that maize, onions, and tomatoes were returned |
| Forecast request serializer | Confirmed validation for commodity, model, and horizon |
| Forecast service | Confirmed that ARIMA model artifacts could be loaded and used |
| Historical price endpoint | Confirmed that seeded historical price records were returned |
| Model metrics endpoint | Confirmed that saved model metrics were returned |
| Prediction history endpoint | Confirmed that saved forecasts could be retrieved |
| Frontend forecast controls | Confirmed that dropdowns and forecast button were visible |
| Chart rendering | Confirmed that forecast and historical charts were displayed |

The forecast endpoint validation rejected invalid commodity names, empty forecast horizons, negative forecast horizons, and unsupported model values. This confirmed that the backend was protected against incorrect input.

### 4.3.2 Integration Testing

Integration testing was carried out to confirm that combined modules worked correctly together. The system includes several interacting modules, so integration testing was essential.

The following integrations were tested:

1. React frontend to Django backend.
2. Django backend to SQLite database.
3. Django backend to saved ARIMA/SARIMA model artifacts.
4. Forecast endpoint to prediction history storage.
5. Model comparison endpoint to saved model metrics.
6. Historical trends page to historical price API.
7. Forecast chart and table to forecast API response.

The complete forecast workflow was tested end to end:

1. User selects a commodity on the frontend.
2. User selects forecast horizon.
3. User clicks the Generate Forecast button.
4. Frontend sends request to backend.
5. Backend validates the request.
6. Backend loads the ARIMA/SARIMA model.
7. Backend generates forecast dates and prices.
8. Backend saves the result to prediction history.
9. Frontend displays chart and table.
10. Prediction History page displays the saved result.

This confirmed that the frontend, backend, database, and saved model artifacts worked together correctly.

### 4.3.3 User Acceptance Testing

User Acceptance Testing was carried out using the expected user workflow of the system. The acceptance testing focused on whether the application could be used by a project examiner, supervisor, agricultural analyst, or student demonstrator without needing technical knowledge of the backend code.

The UAT checklist included the following acceptance conditions:

| UAT Area | Acceptance Condition |
|---|---|
| Dashboard | User can view system summary and recommended model |
| Forecast generation | User can select commodity and horizon and generate forecast |
| Forecast result display | User can view forecast output as chart and table |
| Historical trends | User can view historical price movements |
| Model performance | User can compare ARIMA, LSTM, and Informer |
| Prediction history | User can view previously generated forecasts |
| Error handling | System rejects invalid inputs clearly |

The system satisfied the acceptance conditions because the implemented frontend pages were accessible, forecasts were generated for maize, onions, and tomatoes, charts and tables displayed correctly, and prediction history was saved and retrieved.

## 4.4 Test Cases and Results

This section presents the test cases used to evaluate the system. The final end-to-end test run produced 25 passing test cases and 0 failed test cases.

| Test Case | Expected Result | Actual Result | Status |
|---|---|---|---|
| Backend health endpoint | API returns HTTP 200 with status ok | HTTP 200 returned in 81.38 ms | Pass |
| List commodities endpoint | API returns maize, onions, and tomatoes | HTTP 200 returned in 48.85 ms with all three commodities | Pass |
| Historical prices endpoint | API returns historical rows for all commodities | HTTP 200 returned in 108.0 ms with 192 rows | Pass |
| Model metrics endpoint | API returns ARIMA, LSTM, and Informer metrics | HTTP 200 returned in 37.36 ms with 12 metric rows | Pass |
| Model comparison endpoint | API returns metrics, winners, and timing arrays | HTTP 200 returned in 153.17 ms | Pass |
| Prediction history before forecast | API returns prediction history array | HTTP 200 returned in 130.29 ms | Pass |
| Generate maize forecast | API returns 3 forecast dates and prices | HTTP 201 returned in 687.52 ms | Pass |
| Generate onion forecast | API returns 3 forecast dates and prices | HTTP 201 returned in 825.27 ms | Pass |
| Generate tomato forecast | API returns 3 forecast dates and prices | HTTP 201 returned in 778.69 ms | Pass |
| Prediction history after forecast | New forecasts are saved and retrieved | HTTP 200 returned and history increased | Pass |
| Invalid commodity | Backend rejects wrong commodity | HTTP 400 validation error returned | Pass |
| Empty forecast horizon | Backend rejects empty horizon | HTTP 400 validation error returned | Pass |
| Negative forecast horizon | Backend rejects negative horizon | HTTP 400 validation error returned | Pass |
| Unsupported model | Backend rejects unsupported model | HTTP 400 validation error returned | Pass |
| Dashboard page | Dashboard title and summary cards display | Dashboard loaded successfully | Pass |
| Forecast page | Forecast controls and empty result state display | Forecast page loaded successfully | Pass |
| Maize forecast chart/table | Chart and table display at least 3 forecast rows | 3 rows and charts displayed | Pass |
| Onion forecast chart/table | Chart and table display at least 3 forecast rows | 3 rows and charts displayed | Pass |
| Tomato forecast chart/table | Chart and table display at least 3 forecast rows | 3 rows and charts displayed | Pass |
| Historical trends page | Historical chart and filter display | Page loaded and chart displayed | Pass |
| Model performance page | Comparison charts and table display | Page loaded successfully | Pass |
| Prediction history page | Saved forecasts display in table | History table displayed saved forecasts | Pass |
| Browser console check | No frontend console errors | 0 console errors captured | Pass |
| Django backend log check | No traceback, exception, or HTTP 500 errors | 0 backend error-like entries found | Pass |
| Vite frontend log check | No frontend server errors | 0 frontend server error entries found | Pass |

The test results show that the system performed its required functions correctly. The backend was available, all API endpoints responded, invalid inputs were rejected, forecasts were generated successfully, frontend pages rendered correctly, and prediction history persistence worked as expected.

## 4.5 Performance Evaluation

Performance evaluation was carried out to assess speed, efficiency, and scalability. The evaluation considered API response time, model inference time, frontend rendering, backend stability, and system scalability.

### 4.5.1 API Speed Evaluation

The backend endpoints were tested using automated API checks. The response times recorded during testing are shown below:

| Endpoint/Test | Response Time |
|---|---:|
| Health endpoint | 81.38 ms |
| Commodities endpoint | 48.85 ms |
| Historical prices endpoint | 108.0 ms |
| Model metrics endpoint | 37.36 ms |
| Model comparison endpoint | 153.17 ms |
| Prediction history endpoint | 130.29 ms |
| Maize forecast generation | 687.52 ms |
| Onion forecast generation | 825.27 ms |
| Tomato forecast generation | 778.69 ms |

The non-forecast endpoints responded in under 200 ms during testing. Forecast generation took longer because it required loading and executing the saved ARIMA/SARIMA forecasting process. However, the forecast responses were still below one second, which is acceptable for an academic forecasting dashboard.

### 4.5.2 Model Performance Evaluation

The trained models were evaluated using Mean Absolute Error, Root Mean Squared Error, and Mean Absolute Percentage Error.

| Model | Overall MAE | Overall RMSE | Overall MAPE |
|---|---:|---:|---:|
| ARIMA/SARIMA | 110.621 | 137.140 | 28.838 |
| LSTM | 300.074 | 505.620 | 37.150 |
| Informer | 480.064 | 834.572 | 46.229 |

ARIMA/SARIMA achieved the best overall model performance. It was therefore selected as the default deployment model.

The best model by commodity was:

| Commodity | Best Model |
|---|---|
| Maize | ARIMA/SARIMA |
| Onions | Informer |
| Tomatoes | LSTM |
| Overall deployment | ARIMA/SARIMA |

ARIMA/SARIMA performed best overall because the dataset was small. Classical time-series models often perform better than deep learning models when the available sequence length is limited. The LSTM and Informer models require larger datasets to fully generalize, while ARIMA/SARIMA was able to capture recent trend and autoregressive behavior more reliably.

### 4.5.3 Training and Inference Efficiency

The training and inference times observed during model comparison are shown below:

| Model | Training Time | Inference Time per Test Batch |
|---|---:|---:|
| ARIMA/SARIMA | 528.6 seconds | 107.705 ms |
| LSTM | 282.6 seconds | 21.145 ms |
| Informer | 162.9 seconds | 116.099 ms |

Although ARIMA/SARIMA had the longest training time, this did not negatively affect the deployed application because the web app does not train models during use. It only loads saved models and generates forecasts. The deployed forecast endpoint therefore remains efficient for demonstration and practical use.

### 4.5.4 Frontend Performance Evaluation

The frontend was tested using browser automation. The results confirmed that:

- Dashboard loaded successfully.
- Forecast page loaded successfully.
- Historical trends page loaded successfully.
- Model performance page loaded successfully.
- Prediction history page loaded successfully.
- Forecast charts rendered correctly.
- Forecast tables rendered correctly.
- Browser console errors were zero.

The React build also completed successfully, confirming that the frontend can be compiled for deployment.

### 4.5.5 Scalability Evaluation

The system is suitable for academic demonstration and local use. The architecture is modular and can be scaled with further improvements.

Current scalability features:

- Backend and frontend are separated.
- REST API makes the system extensible.
- Model artifacts are stored separately from application code.
- Database models are structured for commodities, historical prices, forecasts, metrics, and prediction history.
- PostgreSQL can replace SQLite for production deployment.

Scalability limitations:

- SQLite is not ideal for many concurrent users.
- The dataset currently contains only 64 monthly observations.
- Future exogenous variables such as inflation, exchange rate, and weather would require separate forecast or scenario inputs.
- LSTM and Informer models would need more data before being reliable for production deployment.

Recommended production scaling steps:

1. Replace SQLite with PostgreSQL.
2. Host the backend on a production server.
3. Serve the frontend as a static production build.
4. Add authentication if user-specific prediction history is required.
5. Add caching for historical data and model comparison endpoints.
6. Add scheduled model retraining when new data becomes available.
7. Add monitoring for forecast accuracy after deployment.

## 4.6 Application Manual

This section explains how to operate the Farm Produce Price Forecasting System.

### 4.6.1 Backend Startup Procedure

To start the backend server:

1. Open a terminal.
2. Navigate to the backend folder:

```powershell
cd backend
```

3. Run database migrations:

```powershell
python manage.py migrate
```

4. Seed the database with commodities, historical prices, and model metrics:

```powershell
python manage.py seed_data
```

5. Start the Django development server:

```powershell
python manage.py runserver 127.0.0.1:8000
```

6. Open the API documentation at:

```text
http://127.0.0.1:8000/api/docs/
```

### 4.6.2 Frontend Startup Procedure

To start the frontend:

1. Open another terminal.
2. Navigate to the frontend folder:

```powershell
cd frontend
```

3. Install frontend dependencies if they are not already installed:

```powershell
npm.cmd install
```

4. Start the frontend development server:

```powershell
npm.cmd run dev
```

5. Open the application in a browser:

```text
http://127.0.0.1:5173/
```

### 4.6.3 User Operation Steps

The normal user workflow is as follows:

1. Open the application in the browser.
2. View the Dashboard page.
3. Go to the Forecast page.
4. Select a commodity: maize, onions, or tomatoes.
5. Select a forecast horizon.
6. Keep the model as ARIMA/SARIMA for deployed forecasting.
7. Click the Generate Forecast button.
8. View the predicted prices on the forecast chart.
9. View the predicted prices in the forecast table.
10. Go to Prediction History to confirm that the forecast was saved.
11. Go to Historical Trends to inspect historical price movements.
12. Go to Model Performance to compare ARIMA/SARIMA, LSTM, and Informer.

### 4.6.4 Administrator Operation Steps

An administrator or developer can carry out the following operations:

1. Update the dataset when new monthly data becomes available.
2. Re-run feature engineering if new model training is required.
3. Retrain models outside the web application.
4. Save new model artifacts in the appropriate `outputs/` folder.
5. Seed updated metrics into the database.
6. Restart the backend server.
7. Re-test the application before demonstration or deployment.

### 4.6.5 Changeover Procedures

Changeover describes how users move from the existing manual or spreadsheet-based forecasting approach to the implemented web-based system.

For this project, a phased/parallel changeover strategy is recommended. This means the new system should be used alongside the existing manual method for a short period before it becomes the main forecasting tool.

The recommended changeover procedure is:

1. Prepare the cleaned monthly commodity price dataset.
2. Enrich the dataset with external variables.
3. Run feature engineering and model training outside the web app.
4. Validate model performance using the test dataset.
5. Load the selected trained model artifacts into the backend.
6. Seed commodities, historical prices, and model metrics into the database.
7. Start the backend and frontend servers.
8. Compare web application forecasts with existing manual or spreadsheet estimates.
9. If the system output is satisfactory, use the web application as the main forecasting interface.
10. Continue storing generated forecasts in prediction history for audit and review.

The phased/parallel approach is recommended because it reduces risk. Users can compare the new system with the previous method before fully adopting it.

### 4.6.6 System Maintenance

The following maintenance activities are recommended:

1. Update the dataset monthly when new commodity prices become available.
2. Re-check missing values, duplicates, and invalid prices.
3. Refresh external variables such as weather, inflation, exchange rate, petrol price, and food price index.
4. Re-run feature engineering after updating the dataset.
5. Re-train and compare models periodically.
6. Replace model artifacts only after validation.
7. Back up the database regularly.
8. Monitor prediction errors over time.
9. Upgrade from SQLite to PostgreSQL before production deployment.

## 4.7 Chapter Summary

This chapter described the implementation and testing of the Farm Produce Price Forecasting System. The system was developed as a modular web application with a Django REST Framework backend, React frontend, SQLite database, and saved ARIMA/SARIMA forecasting model artifacts. The application allows users to view historical price trends, generate future forecasts, compare model performance, and retrieve prediction history.

The implementation followed a structured process beginning with dataset auditing, enrichment, exploratory analysis, feature engineering, model training, model comparison, and web application development. Three forecasting models were trained and compared: ARIMA/SARIMA, LSTM, and Informer Transformer. ARIMA/SARIMA was selected as the deployed model because it had the best overall performance and was most suitable for the small monthly dataset.

Testing confirmed that the backend endpoints, frontend pages, forecast generation workflow, validation logic, prediction history, charts, and logs worked correctly. The final end-to-end test produced 25 passing test cases and 0 failed test cases. The chapter also presented the application manual and recommended a phased/parallel changeover procedure for adopting the system.

