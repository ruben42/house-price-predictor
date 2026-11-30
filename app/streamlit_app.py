import streamlit as st
import pandas as pd
import joblib
import os


MODEL_PATH = "models/house_price_model.pkl"


st.set_page_config(
    page_title="House Price Predictor",
    page_icon="🏠",
    layout="wide"
)


@st.cache_resource
def load_model():
    if not os.path.exists(MODEL_PATH):
        return None

    return joblib.load(MODEL_PATH)


model = load_model()


st.title("🏠 House Price Predictor")

st.markdown(
    """
    ### Predict the estimated value of a house

    Enter the characteristics of the property below
    to obtain an estimated house price.
    """
)

st.divider()

if model is None:

    st.error(
        "Model not found. Please train the model first "
        "by running: python -m src.train"
    )

else:

    st.subheader("Property characteristics")

    col1, col2 = st.columns(2)

    with col1:

        median_income = st.number_input(
            "Median income (in tens of thousands)",
            min_value=0.1,
            max_value=20.0,
            value=5.0,
            step=0.1
        )

        house_age = st.number_input(
            "Average house age (years)",
            min_value=1.0,
            max_value=60.0,
            value=25.0
        )

        average_rooms = st.number_input(
            "Average number of rooms",
            min_value=1.0,
            max_value=20.0,
            value=6.0
        )

        average_bedrooms = st.number_input(
            "Average number of bedrooms",
            min_value=0.1,
            max_value=10.0,
            value=1.0
        )

    with col2:

        population = st.number_input(
            "Area population",
            min_value=1.0,
            value=1000.0
        )

        average_occupancy = st.number_input(
            "Average occupancy",
            min_value=0.1,
            max_value=20.0,
            value=3.0
        )

        latitude = st.number_input(
            "Latitude",
            min_value=32.0,
            max_value=42.0,
            value=34.05,
            format="%.4f"
        )

        longitude = st.number_input(
            "Longitude",
            min_value=-125.0,
            max_value=-114.0,
            value=-118.25,
            format="%.4f"
        )

    st.divider()

    if st.button("Predict House Price", type="primary"):

        features = pd.DataFrame([{
            "median_income": median_income,
            "house_age": house_age,
            "average_rooms": average_rooms,
            "average_bedrooms": average_bedrooms,
            "population": population,
            "average_occupancy": average_occupancy,
            "latitude": latitude,
            "longitude": longitude
        }])

        prediction = model.predict(features)[0]

        estimated_price = prediction * 100000

        st.success("Prediction completed!")

        st.metric(
            label="Estimated House Price",
            value=f"${estimated_price:,.2f}"
        )

        st.caption(
            "This is an educational estimate based on "
            "the California Housing dataset."
        )


st.divider()

st.markdown(
    """
    **House Price Predictor**

    Built with Python, Scikit-learn and Streamlit.
    """
)