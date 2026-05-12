import streamlit as st
import pandas as pd
import numpy as np

from sklearn.model_selection import train_test_split
from sklearn.preprocessing import StandardScaler
from sklearn.neighbors import KNeighborsRegressor
from sklearn.metrics import mean_absolute_error, mean_squared_error, r2_score


DATA_PATH_DEFAULT = "Housing.csv"
TARGET_COL = "price"

BIN_COLS = [
    "mainroad",
    "guestroom",
    "basement",
    "hotwaterheating",
    "airconditioning",
    "prefarea",
]

NUM_COLS = [
    "area",
    "bedrooms",
    "bathrooms",
    "stories",
    "parking",
]

CAT_COLS = ["furnishingstatus"]


def _normalize_yes_no(df: pd.DataFrame, cols: list[str]) -> pd.DataFrame:
    out = df.copy()
    mapping = {"yes": 1, "no": 0, "Yes": 1, "No": 0, True: 1, False: 0}
    for c in cols:
        if c not in out.columns:
            raise ValueError(f"Missing column: {c}")
        out[c] = out[c].map(mapping)
    if out[cols].isnull().any().any():
        bad = out[cols].columns[out[cols].isnull().any()].tolist()
        raise ValueError(f"Could not map yes/no for column(s): {bad}")
    return out


def _fit_label_encoder(values: pd.Series) -> dict:
    # deterministic mapping based on sorted unique values
    uniques = sorted(values.astype(str).unique().tolist())
    return {v: i for i, v in enumerate(uniques)}


def preprocess_fit(df: pd.DataFrame):
    if TARGET_COL not in df.columns:
        raise ValueError(f"Expected target column '{TARGET_COL}' not found.")

    missing = [c for c in BIN_COLS + NUM_COLS + CAT_COLS if c not in df.columns]
    if missing:
        raise ValueError(f"Missing required columns: {missing}")

    df2 = _normalize_yes_no(df, BIN_COLS)

    furnishing_map = _fit_label_encoder(df2["furnishingstatus"].astype(str))
    df2["furnishingstatus"] = df2["furnishingstatus"].astype(str).map(furnishing_map)

    X = df2[BIN_COLS + NUM_COLS + CAT_COLS].copy()
    y = df2[TARGET_COL].astype(float).copy()

    scaler = StandardScaler()
    return X, y, scaler, furnishing_map


def preprocess_transform(df: pd.DataFrame, scaler: StandardScaler, furnishing_map: dict):
    df2 = df.copy()
    df2 = _normalize_yes_no(df2, BIN_COLS)

    df2["furnishingstatus"] = df2["furnishingstatus"].astype(str).map(furnishing_map)
    if df2["furnishingstatus"].isnull().any():
        raise ValueError("Encountered unknown 'furnishingstatus' value. Please use one of: " + ", ".join(sorted(furnishing_map.keys())))

    X = df2[BIN_COLS + NUM_COLS + CAT_COLS].copy()
    X_scaled = scaler.transform(X)
    return X_scaled


@st.cache_data(show_spinner=False)
def load_default_dataset():
    return pd.read_csv(DATA_PATH_DEFAULT)


def main():
    st.set_page_config(page_title="KNN Regression - Housing", layout="wide")
    st.title("KNN Regression (Streamlit) - Housing.csv")

    st.sidebar.header("Controls")

    k = st.sidebar.slider("Number of neighbors (k)", min_value=1, max_value=25, value=5, step=1)
    test_size = st.sidebar.slider("Test size", min_value=0.1, max_value=0.5, value=0.2, step=0.05)
    random_state = st.sidebar.number_input("Random state", min_value=0, value=42, step=1)

    dataset_mode = st.sidebar.radio("Dataset", ["Use Housing.csv", "Upload CSV"])

    if dataset_mode == "Use Housing.csv":
        df = load_default_dataset()
    else:
        uploaded = st.sidebar.file_uploader("Upload CSV", type=["csv"])
        if uploaded is None:
            st.info("Upload a CSV to continue.")
            return
        df = pd.read_csv(uploaded)

    # Basic validation + training
    try:
        X_all, y_all, scaler, furnishing_map = preprocess_fit(df)
    except Exception as e:
        st.error(str(e))
        return

    X_train, X_test, y_train, y_test = train_test_split(
        X_all, y_all, test_size=float(test_size), random_state=int(random_state)
    )

    X_train_scaled = scaler.fit_transform(X_train)
    X_test_scaled = scaler.transform(X_test)

    model = KNeighborsRegressor(n_neighbors=int(k))
    model.fit(X_train_scaled, y_train)

    y_pred = model.predict(X_test_scaled)

    mae = mean_absolute_error(y_test, y_pred)
    mse = mean_squared_error(y_test, y_pred)
    r2 = r2_score(y_test, y_pred)

    left, right = st.columns([1.2, 1])

    with left:
        st.subheader("Model Performance")
        st.write(f"**MAE:** {mae:,.2f}")
        st.write(f"**MSE:** {mse:,.2f}")
        st.write(f"**R²:** {r2:.4f}")

        st.subheader("Data preview")
        st.dataframe(df.head(10), use_container_width=True)

    with right:
        st.subheader("Predict Price")

        st.caption("Enter feature values to predict `price`. The app uses the same preprocessing as training.")

        def yn_select(col: str):
            return st.selectbox(col, options=["yes", "no"], index=0 if col in BIN_COLS else 0)

        area = st.number_input("area", min_value=0.0, value=7000.0, step=10.0)
        bedrooms = st.number_input("bedrooms", min_value=0.0, value=3.0, step=1.0)
        bathrooms = st.number_input("bathrooms", min_value=0.0, value=2.0, step=1.0)
        stories = st.number_input("stories", min_value=0.0, value=2.0, step=1.0)
        parking = st.number_input("parking", min_value=0.0, value=1.0, step=1.0)

        mainroad = yn_select("mainroad")
        guestroom = yn_select("guestroom")
        basement = yn_select("basement")
        hotwaterheating = yn_select("hotwaterheating")
        airconditioning = yn_select("airconditioning")
        prefarea = yn_select("prefarea")

        furnishingstatus_options = sorted(furnishing_map.keys())
        furnishingstatus = st.selectbox("furnishingstatus", options=furnishingstatus_options, index=0)

        if st.button("Predict", type="primary"):
            input_df = pd.DataFrame(
                [
                    {
                        "area": area,
                        "bedrooms": bedrooms,
                        "bathrooms": bathrooms,
                        "stories": stories,
                        "parking": parking,
                        "mainroad": mainroad,
                        "guestroom": guestroom,
                        "basement": basement,
                        "hotwaterheating": hotwaterheating,
                        "airconditioning": airconditioning,
                        "prefarea": prefarea,
                        "furnishingstatus": furnishingstatus,
                    }
                ]
            )

            try:
                X_scaled = preprocess_transform(input_df, scaler=scaler, furnishing_map=furnishing_map)
                pred = float(model.predict(X_scaled)[0])
                st.success(f"Predicted **price**: {pred:,.2f}")
            except Exception as e:
                st.error(str(e))


if __name__ == "__main__":
    main()

