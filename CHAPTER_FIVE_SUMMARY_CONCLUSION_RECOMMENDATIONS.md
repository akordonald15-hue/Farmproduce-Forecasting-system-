# CHAPTER FIVE

# SUMMARY, CONCLUSION AND RECOMMENDATIONS

## 5.1 Summary

This project focused on the design, development, implementation, and testing of a Farm Produce Price Forecasting System for selected agricultural commodities. The commodities considered in the study were maize, onions, and tomatoes. The major aim of the project was to build a machine-learning-based forecasting system capable of predicting future farm produce prices and presenting the result through a simple web-based application.

The project was motivated by the difficulty farmers, traders, consumers, students, researchers, and agricultural stakeholders face when trying to understand the movement of farm produce prices. In many local markets, food prices are affected by seasonal changes, inflation, fuel cost, exchange rate, weather conditions, transportation cost, and general market pressure. Because of these factors, price movement can become unstable, making it difficult to plan effectively. This project therefore applied data science, time-series forecasting, and software engineering techniques to build a system that can support price prediction and decision-making.

The work began with the auditing of an existing cleaned dataset named `processed_nigeria_agro_data_2021_2026.csv`. The dataset contained monthly observations from January 2021 to April 2026. The original dataset had four columns: date, maize price, onion price, and tomato price. The dataset audit confirmed that the dataset had no missing values, no duplicate records, no duplicate dates, no negative prices, and no inconsistent date formats. The original commodity prices were preserved throughout the project.

After auditing the dataset, external variables were collected and merged with the original data to improve the quality of the forecasting dataset. Weather variables were collected for Port Harcourt using Open-Meteo. These variables included average temperature, rainfall, and relative humidity. Economic indicators such as inflation rate, food inflation, official USD/NGN exchange rate, PMS petrol price, and food price index were also added. Seasonal variables such as rainy season, planting season, and harvest season indicators were created to reflect agricultural seasonality in southern Nigeria. The enriched dataset was saved as `enhanced_farm_prices_dataset.csv`.

Exploratory Data Analysis was then carried out to understand the data before model training. The EDA examined data shape, data types, summary statistics, commodity price trends, yearly and monthly patterns, seasonality, correlations, feature distributions, and outliers. The analysis showed that maize had a high-price regime in 2021 and 2022 before falling sharply from 2023, while onions and tomatoes generally increased into 2024 and 2025 before softening in early 2026. The EDA also showed that economic variables such as food price index, exchange rate, petrol price, and inflation-related variables had notable relationships with commodity prices.

Feature engineering was carried out to prepare the dataset for time-series forecasting. Lag features, rolling averages, rolling standard deviations, percentage change features, momentum features, and cyclical time encodings were created. These features were important because forecasting models require information about past prices, recent trends, price volatility, and seasonal patterns. Leakage prevention was also considered carefully. All lag and rolling features were created using only past values, and chronological splitting was used instead of random splitting.

Three model-ready datasets were created:

| Dataset | Purpose |
|---|---|
| `arima_dataset.csv` | Dataset prepared for ARIMA/SARIMAX modeling |
| `lstm_dataset.csv` | Dataset prepared for LSTM sequence modeling |
| `informer_dataset.csv` | Long-format dataset prepared for Informer Transformer modeling |

The chronological split used for modeling was:

| Split | Date Range | Purpose |
|---|---|---|
| Training | 2022-02-15 to 2024-12-15 | Used to train the models |
| Validation | 2025-01-15 to 2025-08-15 | Used for model selection and tuning |
| Testing | 2025-09-15 to 2026-04-15 | Used for final model evaluation |

Three forecasting approaches were implemented and compared: ARIMA/SARIMA, LSTM, and Informer Transformer. ARIMA/SARIMA was implemented using `statsmodels`. The LSTM model was implemented using PyTorch as a multi-output sequence model. The Informer Transformer model was implemented using an existing reliable PyTorch implementation from `zhouhaoyi/Informer2020`, rather than building the architecture from scratch.

After model training and evaluation, ARIMA/SARIMA achieved the best overall performance across the three commodities. LSTM achieved the best result for tomatoes, while Informer achieved the best result for onions. However, ARIMA/SARIMA was selected as the default deployment model because it had the lowest overall macro-average MAE, RMSE, and MAPE. It was also more suitable for the relatively small monthly dataset used in the project.

The final system was implemented as a web application. The backend was developed with Django and Django REST Framework, while the frontend was developed with React and Vite. SQLite was used as the development database. The backend exposes API endpoints for listing commodities, retrieving historical prices, generating forecasts, viewing model metrics, comparing models, saving prediction history, and retrieving prediction history. The frontend provides pages for Dashboard, Forecast, Historical Trends, Model Performance, and Prediction History.

Testing was carried out on the completed application. The testing covered backend endpoints, frontend pages, invalid inputs, forecast generation for maize, onions, and tomatoes, chart rendering, table rendering, prediction history storage, browser console errors, and backend logs. The final end-to-end testing produced 25 passing test cases and 0 failed test cases. This confirmed that the developed system met the major functional requirements of the project.

## 5.2 Summary of Major Findings

The project produced several important findings from the data analysis, model training, and system implementation stages.

### 5.2.1 Findings from Dataset Audit

The first major finding was that the original dataset was already clean and suitable for enrichment. It contained monthly observations from January 2021 to April 2026, and no missing values, duplicate dates, invalid prices, or negative prices were found. This was important because poor data quality can negatively affect forecasting performance.

### 5.2.2 Findings from Dataset Enrichment

The enrichment process showed that weather and economic variables could be integrated into the price dataset using monthly date alignment. Weather data was successfully obtained for Port Harcourt from Open-Meteo. Economic variables were obtained from sources such as the Central Bank of Nigeria and World Bank Microdata. PMS petrol price and food price index were added using national average data where local Rivers State or Port Harcourt-specific values were not available.

The plantain data search showed that a complete, accessible, machine-readable monthly plantain price series for 2021 to 2026 was not available from the checked sources. Therefore, plantain was not added to avoid fabricating values.

### 5.2.3 Findings from Exploratory Data Analysis

The exploratory analysis showed that the three commodity prices did not behave in exactly the same way. Maize prices were on a much larger scale than onion and tomato prices. Maize also had a sharp decline after the early high-price period. Onions and tomatoes showed a more visible upward movement into 2024 and 2025 before dropping in early 2026.

The EDA also showed that seasonality existed but was limited by the small number of observations per month. The dataset contained only about five to six observations for each calendar month, which made seasonal patterns useful but not extremely strong. The analysis further showed that macroeconomic variables such as exchange rate, petrol price, food price index, and inflation indicators were strongly related to onion and tomato prices.

### 5.2.4 Findings from Feature Engineering

Feature engineering showed that time-series forecasting requires more than raw price values. The addition of lag features, rolling means, rolling standard deviations, percentage changes, and momentum features helped transform the dataset into a model-ready format. Chronological splitting was also necessary to avoid data leakage. This confirmed that proper feature engineering is a critical stage in forecasting projects.

### 5.2.5 Findings from Model Evaluation

The model comparison showed that ARIMA/SARIMA performed best overall. The overall model performance was:

| Model | Overall MAE | Overall RMSE | Overall MAPE |
|---|---:|---:|---:|
| ARIMA/SARIMA | 110.621 | 137.140 | 28.838 |
| LSTM | 300.074 | 505.620 | 37.150 |
| Informer | 480.064 | 834.572 | 46.229 |

The best model per commodity was:

| Commodity | Best Model |
|---|---|
| Maize | ARIMA/SARIMA |
| Onions | Informer |
| Tomatoes | LSTM |
| Overall deployment | ARIMA/SARIMA |

The result showed that deep learning models do not always outperform classical time-series models, especially when the dataset is small. ARIMA/SARIMA was more stable because it is well suited to small time-series datasets and can model recent price behavior, trend, and seasonality effectively.

### 5.2.6 Findings from System Testing

The final system testing showed that the web application worked correctly. The backend returned the expected responses, the frontend pages loaded successfully, forecasts were generated for all three commodities, invalid inputs were rejected, and prediction history was saved and retrieved. The final testing result was:

| Total Test Cases | Passed | Failed |
|---:|---:|---:|
| 25 | 25 | 0 |

This confirmed that the system was functionally ready for demonstration and academic defense.

## 5.3 Conclusion

The project successfully achieved its main objective of developing a web-based farm produce price forecasting system. The system was able to use historical commodity price data, enrich it with external variables, engineer time-series features, train multiple forecasting models, compare their performances, and deploy the best overall model through a web application.

The project demonstrated that a structured data science and software engineering process can be used to build an end-to-end forecasting solution. The process started from data audit and enrichment, moved through EDA and feature engineering, continued to model training and comparison, and ended with backend and frontend implementation. This made the final system more than a standalone machine learning experiment; it became a usable software application.

The comparison of ARIMA/SARIMA, LSTM, and Informer Transformer provided an important conclusion. Although deep learning models are powerful, they require sufficient data to perform well. In this project, the available data was monthly and relatively small. As a result, ARIMA/SARIMA performed best overall because it is more appropriate for small time-series datasets. This finding is important because it shows that model selection should be based on the nature of the dataset and empirical performance, not only on model complexity.

The final web application met the required system functionality. Users can view available commodities, inspect historical trends, generate forecasts, compare model performance, and view previous prediction history. The backend handles validation and error checking, while the frontend presents results in a clear and understandable form. The application also passed the final end-to-end tests with no failed test cases.

Therefore, the project can be concluded as successful. It provides a practical foundation for agricultural price forecasting and demonstrates how machine learning models can be integrated into a real web-based decision-support system.

## 5.4 Contributions of the Project

This project made several contributions from both academic and practical perspectives.

### 5.4.1 Data Contribution

The project produced an enriched farm produce price dataset by combining the original commodity price dataset with weather, economic, fuel, food price, and seasonal indicators. This enriched dataset provides a better foundation for agricultural price forecasting than the original price-only dataset.

### 5.4.2 Methodological Contribution

The project compared classical statistical forecasting, recurrent neural networks, and Transformer-based forecasting. This comparison helped show the strengths and weaknesses of different model families under small monthly agricultural price data conditions.

### 5.4.3 Software Engineering Contribution

The project converted trained model outputs into a working web application. This is important because many machine learning projects stop at model training. In this project, the model was connected to a backend API, database, and frontend dashboard, making the forecasting system usable.

### 5.4.4 Practical Contribution

The system provides a platform that can help users inspect historical price trends and generate future price forecasts for selected farm produce. This can support planning and decision-making for students, researchers, farmers, traders, and agricultural stakeholders.

### 5.4.5 Academic Contribution

The project provides a complete academic case study on how to design, train, compare, deploy, and test forecasting models in a software engineering project. It also provides documentation, screenshots, model reports, and testing evidence that can be used for project defense and future research.

## 5.5 Limitations of the Study

Although the project was successfully completed, some limitations were identified.

### 5.5.1 Limited Dataset Size

The original dataset contained only 64 monthly observations. After feature engineering, only 51 model-ready dates remained. This limited the amount of data available for model training, especially for deep learning models such as LSTM and Informer.

### 5.5.2 Short Test Period

The test period covered only eight months, from September 2025 to April 2026. This means the model evaluation results may be sensitive to the specific behavior of prices during that period.

### 5.5.3 Limited Commodity Coverage

The system currently supports only maize, onions, and tomatoes. Plantain was investigated but not added because a complete accessible monthly data series was not found during the project.

### 5.5.4 Use of National Average External Variables

Some external variables, such as PMS petrol price and food price index, were available as national averages rather than Port Harcourt or Rivers State-specific values. Although national averages are useful, local market values could improve the accuracy of local forecasts.

### 5.5.5 Future Exogenous Variables

Some external variables used during model development, such as future inflation, exchange rate, fuel price, and weather, are not known in advance. For real production forecasting, these variables would need to be forecast separately or supplied as scenarios.

### 5.5.6 Development Database

SQLite was used for development and demonstration. While SQLite is suitable for academic and local use, it is not the best option for high-concurrency production systems. PostgreSQL would be more appropriate for production deployment.

### 5.5.7 Model Generalization

The trained models were evaluated on the available test set, but more years of data and more market locations would be needed to confirm how well the models generalize to wider real-world conditions.

## 5.6 Recommendations

Based on the findings and limitations of the project, the following recommendations are made.

### 5.6.1 Increase the Historical Data Coverage

Future versions of the system should include more years of historical commodity price data. A longer time series would improve model training, provide stronger seasonal evidence, and allow deep learning models to generalize better.

### 5.6.2 Add More Commodities

The system should be extended to include more farm produce such as plantain, cassava, yam, rice, beans, pepper, and garri. This would make the system more useful to a wider range of users.

### 5.6.3 Add More Market Locations

Future work should include market-level or location-specific prices. Adding multiple markets would allow the system to forecast prices for different local areas and compare price behavior across locations.

### 5.6.4 Improve External Data Sources

More local external variables should be added where available. These may include local transport cost, market supply volume, farm gate prices, local rainfall station data, production quantity, storage cost, and distribution cost.

### 5.6.5 Upgrade the Database for Production

SQLite should be replaced with PostgreSQL if the system is moved to production. PostgreSQL would provide better scalability, reliability, concurrent access, and long-term database management.

### 5.6.6 Add User Authentication

If the system is used by multiple users, authentication should be added. This would allow each user to have a private prediction history and make the system more secure.

### 5.6.7 Add Forecast Confidence Intervals

Future versions of the application should display confidence intervals or prediction intervals. This would help users understand the uncertainty around forecasted prices.

### 5.6.8 Implement Scheduled Model Retraining

The current web application does not retrain models. In future, scheduled retraining could be added so that the models are updated automatically when new monthly data becomes available.

### 5.6.9 Add Scenario-Based Forecasting

Since future inflation, fuel price, exchange rate, and weather may not be known, scenario-based forecasting should be added. Users could select optimistic, normal, or pessimistic economic scenarios before generating forecasts.

### 5.6.10 Deploy the System Online

The system is currently suitable for local development and demonstration. Future work should deploy the backend and frontend online so that users can access it remotely.

## 5.7 Suggestions for Further Research

Further research can build on this project in the following ways:

1. Compare weekly and monthly forecasting performance for agricultural prices.
2. Investigate hybrid models such as ARIMA-LSTM or SARIMA-XGBoost.
3. Study the effect of local supply volume on price forecasting accuracy.
4. Use market-level price data to build location-aware forecasting models.
5. Examine how climate variables affect different commodity prices over time.
6. Apply probabilistic forecasting to estimate uncertainty in future prices.
7. Compare Informer with other Transformer models such as Autoformer, FEDformer, and Temporal Fusion Transformer.
8. Develop a mobile version of the forecasting system for farmers and traders.
9. Add automated data collection pipelines from official data sources.
10. Evaluate the system with real users in agricultural markets.

## 5.8 Final Remarks

The Farm Produce Price Forecasting System developed in this project shows how machine learning and software engineering can be combined to solve a practical agricultural problem. The project did not only train forecasting models but also implemented a working system that allows users to interact with the results. The use of ARIMA/SARIMA as the deployed model was justified by the model comparison results, while the inclusion of LSTM and Informer provided useful academic comparison.

The successful completion of the system, together with the final testing result of 25 passed test cases and 0 failed test cases, shows that the application meets its intended purpose. While there is room for improvement, especially in terms of data size, commodity coverage, production deployment, and advanced forecasting features, the current system provides a strong foundation for future agricultural price forecasting research and development.

