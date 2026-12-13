# VirtualWorks Data Science Internship – Task 2: Data Cleaning & Feature Engineering

## Project Overview
This project delivers an end-to-end, reproducible **data cleaning, outlier treatment, feature engineering, categorical encoding, and numerical scaling** pipeline for synthetic Indian used-car marketplace listings (`used_car_listings.csv`). All cleaning rules and feature transformations are implemented once in the reusable module `cleaning_pipeline_starter.py` and verified through the executed analysis notebook `notebooks/task2_data_cleaning.ipynb`.

## Task Objectives
1. Inspect the raw dataset (`4,269` rows × `13` columns) for structural, semantic, and statistical anomalies.
2. Remove exact duplicate rows and re-posted duplicate listings without deleting legitimate similar vehicles.
3. Enforce safe numeric and categorical data types and convert blank/placeholder tokens to `NaN`.
4. Standardize inconsistent categorical spellings, abbreviations, capitalization, and trailing whitespace.
5. Separate physically impossible/corrupt values from valid statistical upper-tail outliers using IQR diagnostics and boxplots.
6. Impute missing values using domain-appropriate strategies rather than blind zero-filling.
7. Engineer at least four meaningful, leak-free features and document them in `outputs/feature_documentation.csv`.
8. Produce both a readable cleaned dataset (`data/cleaned_used_cars.csv`) and an encoded/scaled ML-ready dataset (`data/encoded_used_cars.csv`).
9. Record exact before-and-after row counts in `outputs/cleaning_log.xlsx` and `outputs/cleaning_summary.csv`.

## Dataset Description & Source
- **Source:** Supplied by **VirtualWorks** for Data Science Internship Task 2 (`used_car_listings.csv` and `data_dictionary.csv`). The dataset is synthetic and modelled on real-world Indian used-car listing patterns.
- **Raw Dimensions:** `4,269` rows × `13` columns (`listing_id`, `make`, `body_type`, `fuel`, `transmission`, `year`, `km_driven`, `owners`, `city`, `seller_type`, `engine_cc`, `mileage_kmpl`, `price_lakh`).
- **Original File Integrity:** `data/used_car_listings.csv` is an unmodified byte-for-byte copy of the supplied `used_car_listings.csv` (`SHA-256: 6a83ec4a02be348dc1a2c531bb6cf38dee55327f51ea10c9116537632588c66a`).

## Tools & Technologies Used
- **Python 3.11**
- **Pandas** & **NumPy** for data manipulation and type-safe cleaning
- **Matplotlib** & **Seaborn** for data quality, boxplot, and feature visualizations
- **scikit-learn** (`StandardScaler`, `train_test_split`) for numerical scaling and leak-free split demonstration
- **OpenPyXL** for generating the formatted multi-sheet Excel cleaning log
- **Jupyter Notebook / nbconvert** for reproducible analysis execution

## Project Folder Structure
```text
virtualworks-data-science-task-2/
│
├── data/
│   ├── used_car_listings.csv        # Original untouched dataset
│   ├── cleaned_used_cars.csv        # Readable cleaned dataset + engineered features (4,165 x 18)
│   └── encoded_used_cars.csv        # Encoded & scaled ML-ready dataset (4,165 x 40)
│
├── notebooks/
│   └── task2_data_cleaning.ipynb    # Single executed end-to-end analysis notebook
│
├── outputs/
│   ├── cleaning_log.xlsx            # Multi-sheet Excel log ('Cleaning log' & 'New features')
│   ├── cleaning_summary.csv         # Step-by-step row-count summary table
│   └── feature_documentation.csv    # Engineered feature formulas, types, and purposes
│
├── cleaning_pipeline_starter.py     # Reusable cleaning & feature engineering module
├── cleaning_log_template.xlsx       # Supplied template (preserved)
├── data_dictionary.csv              # Supplied column dictionary (preserved)
├── README.txt                       # Supplied task notes (preserved)
├── used_car_listings.csv            # Supplied original CSV (preserved)
├── README.md                        # Project documentation
├── requirements.txt                 # Python dependencies
└── .gitignore                       # Git exclusions for caches and checkpoints
```

## Data Inspection Summary
Initial inspection of `data/used_car_listings.csv` (`4,269` rows × `13` columns) revealed:
- **Exact duplicate rows:** `25` rows identical across all 13 columns.
- **Re-posted listings:** `64` rows (`UC90xxx` IDs) matching existing listings across all 12 vehicle/listing columns except `listing_id`.
- **Missing values (raw):**
  - `mileage_kmpl`: `200` missing (`44` Electric + `156` Petrol/Diesel/CNG)
  - `owners`: `67` missing
  - `engine_cc`: `44` missing (all `44` are Electric vehicles)
- **Label inconsistencies:**
  - `fuel`: `11` raw variants (`Petrol`, `petrol`, `PETROL`, `Diesel`, `diesel`, `DIESEL`, `CNG`, `cng`, `Electric`, `electric`, `ELECTRIC`)
  - `transmission`: `4` raw variants (`Manual`, `Automatic`, `M`, `A`)
  - `city`: `38` raw variants due to lowercase entries, trailing spaces (e.g., `"Hyderabad "`), and city aliases (`Bangalore` vs `Bengaluru`, `New Delhi` vs `Delhi`)
- **Impossible / corrupt numeric values:**
  - `price_lakh`: `3` zero/near-zero entries (`0.00`, `0.00`, `0.01` lakh) and `3` extreme decimal/unit typos (`980.0`, `1200.0`, `1450.0` lakh)
  - `km_driven`: `3` impossible near-zero odometer values (`0`, `2`, `5` km on used cars) and `6` synthetic placeholder/corrupt readings (`777,777` to `1,500,000` km)

## Data Cleaning Methods & Justification

### Duplicate Handling
1. **Exact duplicates (`25` rows removed):** Dropped rows identical across all columns including `listing_id` (`4,269 -> 4,244`).
2. **Re-posted listings (`64` rows removed):** Dropped rows identical on all 12 non-ID columns (`4,244 -> 4,180`). Listings with matching vehicle make/year/body type but distinct `km_driven`, `price_lakh`, `city`, or `seller_type` were preserved as separate market records.

### Data Type Corrections
- Safely coerced `year`, `km_driven`, `engine_cc`, `mileage_kmpl`, and `price_lakh` via `pd.to_numeric(..., errors="coerce")` after normalizing blank/placeholder strings (`""`, `"NA"`, `"nan"`, `"None"`, `"null"`) to `NaN`.
- Cast `year`, `km_driven`, and `engine_cc` (after EV handling) to `int64`, and `mileage_kmpl` / `price_lakh` to `float64`. `0` rows were lost during type correction (`4,180 -> 4,180`).

### Categorical Standardization
- Stripped leading/trailing whitespace on all string columns.
- Unified `fuel` (`11 -> 4` categories: `Petrol`, `Diesel`, `CNG`, `Electric`), `transmission` (`4 -> 2` categories: `Manual`, `Automatic`), and `city` (`38 -> 12` canonical cities, mapping `Bangalore -> Bengaluru` and `New Delhi -> Delhi`).
- Distinct domain categories (e.g., `Dealer` vs `Individual`, `Petrol` vs `CNG`) were never merged.

### Outlier Handling
Statistical IQR bounds (`Q1 - 1.5*IQR` to `Q3 + 1.5*IQR`) and boxplots were inspected before deciding treatment per column:
- **`price_lakh` (`6` rows removed, `4,180 -> 4,174`):** Removed `3` impossible prices `<= 0.1` lakh (`0.00`, `0.00`, `0.01`) and `3` obvious typos `>= 100` lakh (`980.0`, `1200.0`, `1450.0`). Retained valid high-price IQR outliers (`10.77–16.68` lakh) representing recent 2021–2023 SUVs and MUVs.
- **`km_driven` (`9` rows removed, `4,174 -> 4,165`):** Removed `3` impossible odometer readings `< 100` km (`0`, `2`, `5` km) and `6` corrupt extreme readings `> 500,000` km (`777,777`, `850,000`, `999,999` ×2, `1,200,000`, `1,500,000` km). Retained valid high-mileage IQR outliers (`222,662–420,634` km) belonging to older 2010–2014 cars.
- **`engine_cc` (`0` rows removed):** Retained all `998–2,393` cc values; upper values (`2,184–2,393` cc) are legitimate large SUV/MUV engines.
- **`mileage_kmpl` (`0` rows removed):** Retained all `10.3–32.0` values; upper values reflect efficient CNG (`km/kg`) listings and lower values reflect heavy SUVs.

### Missing-Value Treatment (on the `4,165` valid rows)
- **`engine_cc` (`42` missing):** All `42` missing values belonged to `Electric` vehicles, which have no internal combustion displacement; set to `0` cc.
- **`mileage_kmpl` (`192` missing):**
  - `42` Electric vehicles were set to `0.0` (not applicable to battery electric powertrains, clearly separated by `fuel == "Electric"`).
  - `150` non-Electric vehicles (`105` Petrol, `40` Diesel, `5` CNG) were imputed with the **group median by `(fuel, body_type)`** (falling back to `fuel` median and domain defaults), preserving fuel-specific efficiency distributions.
- **`owners` (`65` missing):** Imputed with the **mode grouped by manufacturing `year`** (falling back to overall mode `"1st"`), reflecting the strong correlation between car age and prior ownership count.
- **Final missing values:** `0` across all `18` columns.

## Feature Engineering Details
Five leak-free features were added via `add_features()` in `cleaning_pipeline_starter.py` (with safe division-by-zero protection):

| Feature | Formula / Rule | Purpose |
|---|---|---|
| `car_age` | `2025 - year` (clipped `>= 0`) | Captures continuous depreciation relative to the `2025` reference year (`2`–`15` years). |
| `age_group` | `0-3 yrs` (`<=3`), `4-7 yrs` (`4-7`), `8-11 yrs` (`8-11`), `12+ yrs` (`>=12`) | Groups vehicles into ordered lifecycle brackets (`422`, `2,037`, `1,159`, `547` listings). |
| `km_per_year` | `km_driven / max(car_age, 1)` | Quantifies annual usage intensity (`100.00` to `36,678.00` km/yr) without division-by-zero risk. |
| `brand_category` | `Budget` (`Renault`, `Maruti Suzuki`, `Tata`), `Mid-Range` (`Volkswagen`, `Hyundai`, `Honda`, `Skoda`), `Upper-Tier` (`Kia`, `Mahindra`, `Toyota`) | Captures manufacturer price-tier positioning supported by observed brand median prices. |
| `engine_tier` | `Electric (0 cc)`, `Compact (<=1200 cc)`, `Mid-Size (1201-1600 cc)`, `Large (>1600 cc)` | Separates Electric vehicles and the three discrete ICE displacement clusters in the dataset. |

*Note on `price_per_km`*: Intentionally **excluded** to avoid target leakage if `price_lakh` is used as the prediction target.

## Encoding & Scaling Methods
- **Categorical Encoding (`data/encoded_used_cars.csv`, `4,165` × `40`):**
  - **Ordinal Encoding** for naturally ordered categories: `owners` (`1, 2, 3`), `age_group` (`0–3`), `brand_category` (`0–2`), and `engine_tier` (`0–3`).
  - **One-Hot Encoding (`drop_first=True`)** for nominal categories (`make`, `body_type`, `fuel`, `transmission`, `city`, `seller_type`), generating `28` non-redundant binary columns.
  - **`listing_id`** is preserved as an identifier and excluded from encoding.
- **Numerical Scaling (`StandardScaler`):**
  - Applied `StandardScaler` to the `6` continuous/multi-scale predictors (`year`, `km_driven`, `engine_cc`, `mileage_kmpl`, `car_age`, `km_per_year`), which handles valid upper-tail spread in `km_driven` and `km_per_year` better than `MinMaxScaler`.
  - Excluded `listing_id` (identifier), `price_lakh` (target variable kept in original lakh INR units), ordinal integers, and binary one-hot indicators.
  - The notebook also demonstrates a leak-free `80/20` `train_test_split` fitting `StandardScaler` strictly on `X_train` before transforming `X_test`.

## Cleaning Log (Actual Row Counts)

| Step | Cleaning step | Columns affected | Rows before | Rows removed | Rows after |
|---:|---|---|---:|---:|---:|
| 1 | Remove exact duplicate rows | All columns | 4,269 | 25 | 4,244 |
| 2 | Remove re-posted duplicate listings | All columns except `listing_id` | 4,244 | 64 | 4,180 |
| 3 | Correct data types | `year`, `km_driven`, `engine_cc`, `mileage_kmpl`, `price_lakh` | 4,180 | 0 | 4,180 |
| 4 | Standardize categorical labels | `fuel`, `transmission`, `city`, text columns | 4,180 | 0 | 4,180 |
| 5 | Remove impossible/typo `price_lakh` entries | `price_lakh` | 4,180 | 6 | 4,174 |
| 6 | Remove corrupt `km_driven` entries | `km_driven` | 4,174 | 9 | 4,165 |
| 7 | Impute missing values | `engine_cc`, `mileage_kmpl`, `owners` | 4,165 | 0 | 4,165 |
| 8 | Engineer domain features | `car_age`, `age_group`, `km_per_year`, `brand_category`, `engine_tier` | 4,165 | 0 | 4,165 |

## Output Files Description
- **`data/cleaned_used_cars.csv`**: `4,165` rows × `18` columns with standardized readable labels, zero missing values, and 5 engineered features (`price_lakh` range: `0.31`–`16.68` lakh, `km_driven` range: `800`–`420,634` km).
- **`data/encoded_used_cars.csv`**: `4,165` rows × `40` columns with ordinal/one-hot encodings and `StandardScaler`-normalized numerical predictors (`listing_id` and `price_lakh` unscaled).
- **`outputs/cleaning_log.xlsx`**: Multi-sheet Excel workbook (`Cleaning log` and `New features`) formatted from `cleaning_log_template.xlsx`.
- **`outputs/cleaning_summary.csv`**: CSV export of the 8-step cleaning log.
- **`outputs/feature_documentation.csv`**: Documentation of all 5 engineered features (name, data type, description, formula, purpose).

## How to Install Dependencies
```bash
pip install -r requirements.txt
```

## How to Run the Notebook
```bash
jupyter nbconvert --to notebook --execute --inplace notebooks/task2_data_cleaning.ipynb
```
Or open `notebooks/task2_data_cleaning.ipynb` interactively in Jupyter / VS Code and run all cells from top to bottom.

## How to Use the Reusable Cleaning Function
```python
import pandas as pd
from cleaning_pipeline_starter import clean_listings

raw_df = pd.read_csv("data/used_car_listings.csv")
cleaned_df = clean_listings(raw_df)

# Optional: inspect the structured step-by-step row log as well
cleaned_df, log_df = clean_listings(raw_df, include_features=True, return_log=True)
```
You can also run the module directly from the command line to regenerate `data/cleaned_used_cars.csv`:
```bash
python cleaning_pipeline_starter.py
```

## Conclusion
Out of `4,269` raw listings, `104` invalid/duplicate records (`25` exact duplicates, `64` re-posted listings, `6` corrupt prices, `9` corrupt odometer readings) were removed while preserving legitimate extreme values. All `299` post-deduplication missing values across `engine_cc`, `mileage_kmpl`, and `owners` were resolved with justified domain methods, `5` leak-free engineered features were added, and both the readable cleaned dataset (`4,165 × 18`) and the encoded/scaled ML dataset (`4,165 × 40`) passed end-to-end verification in both the notebook and the standalone reusable pipeline.
