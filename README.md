## GTC ML Project 1 — Hotel Booking Analysis

### Overview
This project explores and models the public Hotel Bookings dataset to understand booking behaviors, cancellations, seasonality, and factors influencing demand. The work is implemented in the notebook `HotelBookingP1.ipynb` and uses the dataset `hotel_bookings.csv`.

### Dataset
- **File**: `hotel_bookings.csv`
- **Source**: Publicly available hotel bookings dataset (commonly used in ML/EDA demos)
- **Rows/Columns (typical)**: ~119k rows, ~32 columns
- **Primary prediction targets (examples)**:
  - Cancellation likelihood: `is_canceled` (binary classification)
  - Price forecasting: `adr` Average Daily Rate (regression)
- **Key columns (short data dictionary)**:
  - `hotel`: City Hotel or Resort Hotel
  - `is_canceled`: 1 if booking canceled, 0 otherwise
  - `lead_time`: Days between booking and arrival
  - `arrival_date_year`, `arrival_date_month`, `arrival_date_week_number`, `arrival_date_day_of_month`
  - `stays_in_weekend_nights`, `stays_in_week_nights`: Nights stayed
  - `adults`, `children`, `babies`: Guest counts
  - `meal`: Meal type
  - `country`: Country code of origin
  - `market_segment`, `distribution_channel`
  - `is_repeated_guest`: 1 if repeat guest
  - `previous_cancellations`, `previous_bookings_not_canceled`
  - `reserved_room_type`, `assigned_room_type`
  - `booking_changes`: Number of changes to the booking
  - `deposit_type`: No Deposit / Non Refund / Refundable
  - `agent`, `company`: IDs for booking agent/company (may be missing)
  - `days_in_waiting_list`
  - `customer_type`: Transient/Contract/Group, etc.
  - `adr`: Average Daily Rate (EUR)
  - `required_car_parking_spaces`
  - `total_of_special_requests`
  - `reservation_status`: Canceled/Check-Out/No-Show
  - `reservation_status_date`: Date of the status

### Project Structure
- `HotelBookingP1.ipynb` — Main analysis and modeling notebook
- `hotel_bookings.csv` — Raw dataset used by the notebook
- `README.md` — Project documentation


### Environment Setup (Windows)
```bash
# 1) Create and activate a virtual environment
python -m venv .venv
.venv\Scripts\activate

# 2) Upgrade pip
python -m pip install --upgrade pip

# 3) Install dependencies (or use requirements.txt if present)
pip install jupyter pandas numpy matplotlib seaborn scikit-learn plotly

# 4) Launch Jupyter
jupyter notebook
```

If you prefer Visual Studio Code, install the Python and Jupyter extensions, open the folder, and run the notebook directly.

### Running the Notebook
1. Ensure `hotel_bookings.csv` is present in the project root (same folder as the notebook).
2. Open `HotelBookingP1.ipynb`.
3. Select the virtual environment kernel if prompted.
4. Run cells from top to bottom. Adjust any file paths if you moved the dataset.

### Reproducibility
- Set a random seed in modeling cells for consistent results.
- Record library versions if results are critical:
```python
import platform, numpy, pandas, sklearn
print("Python:", platform.python_version())
print("numpy/pandas/sklearn:", numpy.__version__, pandas.__version__, sklearn.__version__)
```
- For deterministic scikit-learn models, set `random_state=42` (or your chosen seed).
- Consider exporting the environment with `pip freeze > requirements.txt`.

### Data Cleaning Strategy
- Validate schema: dtypes, unique values, and expected ranges
- Handle missing values:
  - `children`, `agent`, `company` commonly contain missing values
  - Decide between imputation vs. categorical “Unknown” grouping
- Remove or cap outliers (e.g., extreme `adr` values)
- Create consistent date fields: convert `reservation_status_date`, derive `arrival_date` if needed
- Drop exact duplicates if present
- Ensure numeric columns are truly numeric (coerce errors)

### Exploratory Data Analysis (EDA)
- Univariate distributions: guests, lead time, stays, `adr`
- Bivariate relationships: `is_canceled` vs. lead time, ADR, seasonality
- Seasonality: by month/week, hotel type, market segment
- Customer segmentation: market segment, distribution channel, country
- Room assignment dynamics: reserved vs assigned room type
- Operational metrics: parking spaces, special requests, waiting list days
- Visuals: histograms, boxplots, heatmaps, bar charts, line charts

### Feature Engineering
- Dates: month, quarter, is_weekend_arrival, season
- Demand proxies: total nights, total guests, guests_per_night
- Categorical encodings: one-hot or target encoding for `market_segment`, `distribution_channel`, `deposit_type`, room types
- History: indicators for previous cancellations or repeat guest
- Price-related: ADR per guest, ADR per night
- Interactions: hotel type × season, deposit × lead time

### Modeling
- Problem 1 (Classification): Predict `is_canceled`
  - Baselines: DummyClassifier, Logistic Regression
  - Tree-based: RandomForest, XGBoost/LightGBM (optional if allowed)
  - Metrics: ROC AUC (primary), F1/Precision/Recall, Accuracy
  - Calibration: check probability calibration for decision thresholds
- Problem 2 (Regression): Predict `adr`
  - Baselines: Mean regressor, Linear Regression
  - Tree-based: RandomForestRegressor, GradientBoosting
  - Metrics: MAE, RMSE, R²

### Validation & Tuning
- Train/validation/test split or K-fold cross-validation (e.g., StratifiedKFold for classification)
- Hyperparameter search: GridSearchCV or RandomizedSearchCV
- Guard against leakage:
  - Fit scalers/encoders only on training data within a Pipeline
  - Use ColumnTransformer to manage mixed dtypes

### Example Modeling Skeleton (scikit-learn)
```python
from sklearn.compose import ColumnTransformer
from sklearn.preprocessing import OneHotEncoder, StandardScaler
from sklearn.pipeline import Pipeline
from sklearn.linear_model import LogisticRegression
from sklearn.model_selection import train_test_split, cross_val_score
from sklearn.metrics import roc_auc_score

X = df.drop(columns=["is_canceled"]) 
y = df["is_canceled"]

numeric_features = ["lead_time", "stays_in_week_nights", "stays_in_weekend_nights", "adults", "children", "babies", "adr"]
categorical_features = ["hotel", "arrival_date_month", "market_segment", "distribution_channel", "deposit_type", "customer_type", "reserved_room_type", "assigned_room_type"]

preprocess = ColumnTransformer([
    ("num", StandardScaler(), numeric_features),
    ("cat", OneHotEncoder(handle_unknown="ignore"), categorical_features),
])

model = Pipeline([
    ("prep", preprocess),
    ("clf", LogisticRegression(max_iter=1000, random_state=42))
])

X_train, X_test, y_train, y_test = train_test_split(X, y, test_size=0.2, stratify=y, random_state=42)
model.fit(X_train, y_train)
proba = model.predict_proba(X_test)[:, 1]
print("ROC AUC:", roc_auc_score(y_test, proba))
```

### Results & Reporting
- Summarize key EDA findings: seasonality peaks, cancellation drivers, price distributions
- Report model performance with confidence intervals when possible
- Provide feature importance or SHAP explanations for interpretability
- Export plots/tables to `reports/` and optionally save models to `artifacts/`

### Requirements
If desired, create `requirements.txt` with pinned versions used in the notebook. Example baseline:
```
jupyter
pandas
numpy
matplotlib
seaborn
scikit-learn
plotly
```

### Troubleshooting
- If Jupyter cannot find the kernel, ensure the virtual environment is activated before launching Jupyter.
- If file paths fail due to non-ASCII characters in the path, use raw strings in Python or move the project to a simple ASCII path.
- Large plots: if notebook becomes heavy, clear outputs or downsample for quick EDA.
- Memory: read with `low_memory=False` and set dtypes to reduce usage if needed.

### Contribution
- Use a feature branch for changes; keep notebook cells ordered and rerun all before commit
- Prefer deterministic seeds and record versions when reporting results
- Keep outputs lightweight (export heavy assets to `reports/` instead of embedding)

### License
www.linkedin.com/in/mostafa-genidy-9214b82a7

### Acknowledgements
Thanks to the maintainers of the Hotel Bookings dataset and the open-source Python ecosystem used in this project.