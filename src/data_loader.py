from sklearn.datasets import fetch_california_housing
import pandas as pd


def load_data():
    """
    Loads the California Housing dataset.
    Returns a Pandas DataFrame.
    """

    housing = fetch_california_housing(as_frame=True)

    df = housing.frame.copy()

    df.rename(
        columns={
            "MedInc": "median_income",
            "HouseAge": "house_age",
            "AveRooms": "average_rooms",
            "AveBedrms": "average_bedrooms",
            "Population": "population",
            "AveOccup": "average_occupancy",
            "Latitude": "latitude",
            "Longitude": "longitude",
            "MedHouseVal": "house_price"
        },
        inplace=True
    )

    return df


if __name__ == "__main__":
    df = load_data()

    print("Dataset loaded successfully!")
    print(df.head())
    print("\nDataset shape:", df.shape)
    print("\nMissing values:")
    print(df.isnull().sum())