import joblib
import pandas as pd


MODEL_PATH = "models/house_price_model.pkl"


def predict_house_price(features):

    model = joblib.load(MODEL_PATH)

    input_data = pd.DataFrame([features])

    prediction = model.predict(input_data)[0]

    # Dataset values are expressed in units of $100,000.
    predicted_price = prediction * 100000

    return predicted_price


if __name__ == "__main__":

    house = {
        "median_income": 5.0,
        "house_age": 25.0,
        "average_rooms": 6.0,
        "average_bedrooms": 1.0,
        "population": 1000.0,
        "average_occupancy": 3.0,
        "latitude": 34.05,
        "longitude": -118.25
    }

    price = predict_house_price(house)

    print(f"Estimated house price: ${price:,.2f}")