# Bike Sharing Demand Prediction

An academic machine-learning project to explore and predict hourly bike rental
demand (`cnt`) from calendar and weather information. This is a supervised
regression task.

## Datasets

The CSV files are in `data/`.

| File | Rows | Columns | Description |
|---|---:|---:|---|
| `bike_train.csv` | 10,389 | 15 | Training records; includes target `cnt` |
| `bike_validation.csv` | 3,502 | 15 | Labeled records used for model comparison |
| `bike_test_inputs.csv` | 3,488 | 14 | Unlabeled inputs; does not include `cnt` |

`sample_id` identifies records and is not a model feature. The model uses
calendar fields and normalized weather/temperature fields. The preprocessing
helper parses `dteday` and derives `date_day`; the raw date string is not passed
to the estimator.

## Validation model comparison

Candidates were fitted on the training data and compared on the validation
data. The table shows the saved validation results; MAE is the selection
criterion, with lower values preferred.

| Model | Validation MAE | Validation RMSE | Validation R² |
|---|---:|---:|---:|
| HistGradientBoostingRegressor | 73.2848 | 100.9918 | 0.7802 |
| RandomForestRegressor | 85.3703 | 117.6598 | 0.7016 |
| DecisionTreeRegressor | 86.1976 | 122.5715 | 0.6762 |
| LinearRegression | 106.2372 | 139.0645 | 0.5832 |

HistGradientBoostingRegressor had the lowest validation MAE and was selected.
The final pipeline is refitted using the combined labeled training and
validation datasets. The test data is reserved for prediction and has no target,
so no test accuracy is reported.

Exploration and modeling walkthroughs are in
[`notebooks/01_data_analysis.ipynb`](notebooks/01_data_analysis.ipynb) and
[`notebooks/02_model_training.ipynb`](notebooks/02_model_training.ipynb).

## Setup on Windows

Open PowerShell in the project folder and create/activate a virtual environment:

```powershell
py -3.13 -m venv .venv
.\.venv\Scripts\Activate.ps1
python -m pip install --upgrade pip
python -m pip install pandas numpy matplotlib seaborn scikit-learn joblib jupyter fastapi uvicorn
```

## Train and predict

From the project root, train and save the selected pipeline, then generate
predictions for the unlabeled test inputs:

```powershell
python src\train.py
python src\predict.py
```

The trained model is saved to `models/bike_model.joblib`. Predictions are saved
to `outputs/predictions.csv` with exactly `sample_id` and `predicted_cnt`.

## Run the local prediction API

After training the model, start the API from the project root:

```powershell
python -m uvicorn src.app:app --reload
```

The saved model is loaded when the API starts; it is not retrained on startup.
The service provides `GET /`, `GET /health`, and `POST /predict`. Visit
<http://127.0.0.1:8000/docs> for interactive API documentation.

### Example prediction request

Send the raw predictor fields to `/predict`. `dteday` is parsed and converted
to `date_day` by the shared preprocessing helper. Include every predictor, but
do not include `sample_id` or `cnt`.

```powershell
$body = @{
    dteday = "2012-08-07"
    season = 3
    yr = 1
    mnth = 8
    hr = 0
    holiday = 0
    weekday = 2
    workingday = 1
    weathersit = 1
    temp = 0.70
    atemp = 0.6667
    hum = 0.84
    windspeed = 0.194
} | ConvertTo-Json

Invoke-RestMethod `
    -Uri "http://127.0.0.1:8000/predict" `
    -Method Post `
    -ContentType "application/json" `
    -Body $body
```

The response contains a `predicted_cnt` value. Pydantic checks field types and
required predictors; extra fields such as `sample_id` and `cnt`, and non-finite
continuous values, are rejected. Observed dataset extrema are not imposed as
hard limits because they do not define every valid future input.
