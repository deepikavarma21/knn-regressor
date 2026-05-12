# KNN Regression (Streamlit) - Housing.csv

This Streamlit app trains a **K-Nearest Neighbors Regressor** to predict **`price`** using the provided `Housing.csv` dataset.

## Dataset

- Input file: `Housing.csv`
- Target: `price`
- Features:
  - Numeric: `area, bedrooms, bathrooms, stories, parking`
  - Binary (yes/no) mapped to 1/0: `mainroad, guestroom, basement, hotwaterheating, airconditioning, prefarea`
  - Categorical encoded: `furnishingstatus` (label-encoded)

## Run

1. Install dependencies:
   ```bash
   pip install -r requirements.txt
   ```
2. Start Streamlit:
   ```bash
   streamlit run app.py
   ```

## App Features

- Model metrics on a train/test split (MAE, MSE, R2)
- Interactive prediction form (enter feature values and get predicted `price`)
