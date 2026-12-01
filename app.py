import streamlit as st
import pandas as pd
from sklearn.pipeline import Pipeline
from sklearn.compose import ColumnTransformer
from sklearn.impute import SimpleImputer
from sklearn.preprocessing import StandardScaler, OneHotEncoder
from sklearn.linear_model import LinearRegression

URL = "https://raw.githubusercontent.com/ageron/handson-ml2/master/datasets/housing/housing.csv"

st.set_page_config(page_title="California House Price Predictor")


@st.cache_resource
def train_model():
    df = pd.read_csv(URL)
    X = df.drop("median_house_value", axis=1)
    y = df["median_house_value"]

    num_cols = X.select_dtypes(include="number").columns
    cat_cols = ["ocean_proximity"]

    num_pipe = Pipeline([
        ("imputer", SimpleImputer(strategy="median")),
        ("scaler", StandardScaler()),
    ])
    preprocess = ColumnTransformer([
        ("num", num_pipe, num_cols),
        ("cat", OneHotEncoder(handle_unknown="ignore"), cat_cols),
    ])
    pipe = Pipeline([("prep", preprocess), ("model", LinearRegression())])
    pipe.fit(X, y)
    return pipe, X


model, X = train_model()

st.title("California House Price Predictor")
st.write("Multiple Linear Regression (scikit-learn Pipeline) trained on California housing data.")

col1, col2 = st.columns(2)
with col1:
    median_income = st.slider("Median income (x $10k)", 0.5, 15.0, 3.5)
    housing_median_age = st.slider("Housing median age", 1, 52, 29)
    total_rooms = st.number_input("Total rooms", 1, 40000, 2000)
    total_bedrooms = st.number_input("Total bedrooms", 1, 7000, 400)
with col2:
    population = st.number_input("Population", 1, 36000, 1200)
    households = st.number_input("Households", 1, 6000, 400)
    longitude = st.slider("Longitude", -124.35, -114.3, -119.5)
    latitude = st.slider("Latitude", 32.5, 42.0, 35.6)

ocean = st.selectbox(
    "Ocean proximity",
    ["<1H OCEAN", "INLAND", "NEAR OCEAN", "NEAR BAY", "ISLAND"],
)

if st.button("Predict price"):
    row = pd.DataFrame([{
        "longitude": longitude,
        "latitude": latitude,
        "housing_median_age": housing_median_age,
        "total_rooms": total_rooms,
        "total_bedrooms": total_bedrooms,
        "population": population,
        "households": households,
        "median_income": median_income,
        "ocean_proximity": ocean,
    }])[X.columns]
    price = model.predict(row)[0]
    st.success(f"Predicted median house value: ${price:,.0f}")
