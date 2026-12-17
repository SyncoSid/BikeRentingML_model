# Bike Sharing Demand Prediction

An academic machine learning project to explore and predict hourly bike rental demand using calendar, weather, and temperature information.

## Project objective

The goal is to predict the number of bike rentals (`cnt`) for an hour based on features such as hour, season, weather, temperature, and humidity. This is a supervised regression problem.

The project is being developed in stages. The current work focuses on inspecting the datasets and performing exploratory data analysis (EDA). Model training and a FastAPI prediction service are planned next.

## Datasets

The CSV files are stored in `data/`.

| File | Rows | Columns | Description |
|---|---:|---:|---|
| `bike_train.csv` | 10,389 | 15 | Training records; includes the target `cnt` |
| `bike_validation.csv` | 3,502 | 15 | Validation records; includes `cnt` for model comparison |
| `bike_test_inputs.csv` | 3,488 | 14 | Test records; does not include `cnt` |

The target column is `cnt`. The `sample_id` column identifies each record and should not be used as a predictive feature. The temperature, humidity, and wind speed fields are normalized values.

## Current progress

- Data analysis notebook created at `notebooks/01_data_analysis.ipynb`
- Dataset dimensions, columns, data types, missing values, duplicates, and category distributions are inspected
- Notebook includes summaries and visualizations of rental demand and its relationships with selected features
- Model training, final test predictions, and the API are future project stages

## Technology

- Python
- pandas and NumPy
- Matplotlib and Seaborn
- Jupyter Notebook
- scikit-learn
- FastAPI (planned)
- Git and GitHub

## Setup on Windows

Open PowerShell in the project folder and create a virtual environment:

```powershell
py -3.13 -m venv .venv
.\.venv\Scripts\Activate.ps1
