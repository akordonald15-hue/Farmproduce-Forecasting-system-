# Merge Report

## Output files
- Enhanced dataset: `enhanced_farm_prices_dataset.csv`
- Data dictionary: `data_dictionary.xlsx`

## New columns added
- `year`
- `month`
- `time_idx`
- `month_sin`
- `month_cos`
- `rainy_season_indicator`
- `planting_season_indicator`
- `harvest_season_indicator`
- `avg_temperature_c`
- `rainfall_mm`
- `relative_humidity_pct`
- `inflation_yoy_pct`
- `inflation_12m_avg_pct`
- `food_inflation_yoy_pct`
- `food_inflation_12m_avg_pct`
- `core_less_farm_produce_inflation_yoy_pct`
- `usd_ngn_official_avg_rate`
- `usd_ngn_observation_days`
- `pms_petrol_price_ngn_per_litre`
- `pms_petrol_inflation_yoy_pct`
- `pms_petrol_price_trust_score`
- `worldbank_food_price_index`
- `worldbank_food_price_index_inflation_yoy_pct`
- `worldbank_food_price_index_trust_score`

## Merge strategy
- The original dataset uses dates on the 15th of each month.
- External sources were normalized to calendar month using a `YYYY-MM` month key.
- All joins were left joins from the original dataset, preserving exactly 64 original rows.
- The final `date` column remains the original 15th-of-month date.

## Transformations performed
- Open-Meteo daily weather was aggregated by month: mean temperature, total rainfall, and mean relative humidity.
- CBN daily US dollar central exchange rates were averaged by month; the number of daily observations was retained in `usd_ngn_observation_days`.
- CBN inflation values were converted from strings to numeric percent values.
- World Bank RTEP and RTFP monthly `National Average` close estimates were selected and converted to numeric fields.
- Cyclical month encodings and sequential `time_idx` were derived for Transformer-style time series modeling.
- Planting, harvest, and rainy season indicators were calendar-derived and documented assumptions.

## Missing values handled
- No missing values were present after merging.
- No interpolation or fabricated values were used.
- Sources that did not provide complete monthly coverage were not merged.

## Assumptions
- Weather: Port Harcourt coordinates were used because the project priority location is Port Harcourt/Rivers State.
- Fuel: RTEP has no Rivers/Port Harcourt rows, so `National Average` petrol/gasoline close estimate was used.
- Food price index: RTFP has no Rivers/Port Harcourt rows, so `National Average` food price index was used.
- Season indicators: southern Nigeria/Port Harcourt is treated as a bimodal rainfall area. Planting months are approximated as March-April and September; harvest months as June-August and December-January; rainy season as April-October.
- Plantain: not merged because no continuous machine-readable 2021-2026 plantain price series was found in World Bank RTFP or WFP/HDX, and accessible NBS Selected Food Price Watch materials did not provide a complete bulk series for the project period.

## Plantain verification
- World Bank RTFP plantain columns found: `[]`.
- WFP/HDX plantain commodity hits: `[]` (checked 43 unique WFP commodity names).
- Recommended next source if plantain is essential: request/download the complete NBS Selected Food Price Watch tables for January 2021-April 2026 and extract the national average `Plantain (ripe/unripe)` series.
