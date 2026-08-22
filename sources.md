# Sources Used

## Original dataset
- `processed_nigeria_agro_data_2021_2026.csv` in the project workspace. Original price values were preserved unchanged.

## Weather
- Open-Meteo Historical Weather API. Port Harcourt coordinates used: latitude `4.8156`, longitude `7.0498`. Daily variables requested: `temperature_2m_mean`, `precipitation_sum`, `relative_humidity_2m_mean`; aggregated to monthly values.
- API URL used: `https://archive-api.open-meteo.com/v1/archive?latitude=4.8156&longitude=7.0498&start_date=2021-01-01&end_date=2026-04-30&daily=temperature_2m_mean%2Cprecipitation_sum%2Crelative_humidity_2m_mean&timezone=Africa%2FLagos`

## Inflation and official exchange rate
- Central Bank of Nigeria, Inflation Rate API: `https://www.cbn.gov.ng/api/GetAllInflationRates`
- Central Bank of Nigeria, Exchange Rates API: `https://www.cbn.gov.ng/api/GetAllExchangeRates`
- CBN pages referenced: `https://www.cbn.gov.ng/rates/inflrates.html`, `https://www.cbn.gov.ng/rates/ExchRateByCurrency.html`

## PMS petrol price
- World Bank Microdata Library, Nigeria Monthly energy price estimates by product and market, RTEP. Latest data file used: `NGA_RTEP_mkt_2007_2026-05-18.zip` (`2026-05-18`).
- Download API: `https://microdata.worldbank.org/api/downloads/NGA_2023_RTEP_v01_M/files?type=data`
- Dataset page: `https://microdata.worldbank.org/index.php/catalog/6129`
- Note: Rivers/Port Harcourt rows were not available in this dataset, so the `National Average` series was used.

## Food price index / food price inflation proxy
- World Bank Microdata Library, Nigeria Monthly food price estimates by product and market, RTFP. Latest data file used: `NGA_RTFP_mkt_2007_2026-05-18.zip` (`2026-05-18`).
- Download API: `https://microdata.worldbank.org/api/downloads/NGA_2021_RTFP_v02_M/files?type=data`
- Dataset page: `https://microdata.worldbank.org/index.php/catalog/4503`

## Season indicators
- FAO/GIEWS Nigeria Country Brief: `https://www.fao.org/giews/countrybrief/country.jsp?code=NGA`
- The brief identifies southern bimodal rainfall areas and notes main-season maize planting and June-August harvest timing. This was used to create approximate planting/harvest calendar indicators for southern Nigeria/Port Harcourt.

## Plantain search
- World Bank RTFP Nigeria data file checked for columns containing `plantain`: none found.
- WFP/HDX Nigeria food price CSV checked for commodity names containing `plantain`: none found. WFP CSV source: `https://data.humdata.org/dataset/wfp-food-prices-for-nigeria`
- NBS Selected Food Price Watch catalog reviewed: `https://microdata.nigerianstat.gov.ng/index.php/catalog/162`. The catalog/reports indicate selected food price reporting, and search results show plantain appears in some reports, but a continuous machine-readable 2021-2026 monthly plantain series was not available from the accessible bulk sources during this run.

## Official PMS reference checked
- NBS Premium Motor Spirit Price Watch catalog reviewed: `https://microdata.nigerianstat.gov.ng/index.php/catalog/157`. The visible catalog provides recent monthly files but not a continuous machine-readable 2021-2026 series in the accessible listing; World Bank RTEP was used for continuity.
