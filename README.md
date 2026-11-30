
# 🏠 House Price Predictor

A Machine Learning project that predicts house prices based on
housing characteristics and geographical location.

## 📌 Project Overview

The objective of this project is to develop a predictive model
capable of estimating house prices using the California Housing
Dataset.

The project explores data analysis, data preprocessing,
machine learning model training, model evaluation and
interactive predictions.

## 🎯 Objectives

- Explore and understand housing data.
- Perform exploratory data analysis (EDA).
- Prepare and preprocess the dataset.
- Train different regression algorithms.
- Compare model performance.
- Select and save the best-performing model.
- Build an interactive prediction application.

## 🛠️ Technologies

- Python
- Pandas
- NumPy
- Matplotlib
- Seaborn
- Scikit-learn
- Joblib
- Streamlit
- Jupyter Notebook

## 📊 Dataset

**California Housing Dataset**

The dataset contains information about housing in California.

Features include:

| Feature | Description |
|---|---|
| median_income | Median income in the area |
| house_age | Average house age |
| average_rooms | Average number of rooms |
| average_bedrooms | Average number of bedrooms |
| population | Area population |
| average_occupancy | Average occupancy |
| latitude | Geographical latitude |
| longitude | Geographical longitude |

**Target variable:** `house_price`

The target represents the median house value in units
of $100,000.

The dataset is automatically downloaded through
Scikit-learn when running the training script.

## 🤖 Machine Learning Models

Two regression algorithms are evaluated:

1. Linear Regression
2. Random Forest Regressor

The models are evaluated using:

- MAE (Mean Absolute Error)
- RMSE (Root Mean Squared Error)
- R² Score

The model with the highest R² score is selected and saved.

## 📁 Project Structure

```text
house-price-predictor/
│
├── app/
│   └── streamlit_app.py
│
├── data/
│   └── README.md
│
├── models/
│   └── .gitkeep
│
├── notebooks/
│   └── 01_exploratory_data_analysis.ipynb
│
├── reports/
│   └── .gitkeep
│
├── src/
│   ├── __init__.py
│   ├── data_loader.py
│   ├── train.py
│   └── predict.py
│
├── .gitignore
├── requirements.txt
├── README.md
└── main.py
```

## ⚙️ Installation

### 1. Clone the repository

```bash
git clone https://github.com/ruben42/house-price-predictor.git
```

### 2. Navigate to the project directory

```bash
cd house-price-predictor
```

### 3. Create a virtual environment

```bash
python -m venv venv
```

Activate it:

**Windows:**

```bash
venv\Scripts\activate
```

**macOS / Linux:**

```bash
source venv/bin/activate
```

### 4. Install dependencies

```bash
pip install -r requirements.txt
```

## 🚀 Usage

### Train the Machine Learning models

```bash
python main.py
```

This command:

- Loads the dataset.
- Trains Linear Regression.
- Trains Random Forest.
- Evaluates both models.
- Selects the best model.
- Saves the trained model in `models/`.
- Saves evaluation metrics in `reports/`.

### Run a prediction

```bash
python -m src.predict
```

### Launch the Streamlit application

```bash
streamlit run app/streamlit_app.py
```

The application allows users to enter housing characteristics
and obtain an estimated house price.

## 📈 Model Evaluation

The models are evaluated using:

| Metric | Purpose |
|---|---|
| MAE | Measures average absolute prediction error |
| RMSE | Penalizes larger prediction errors |
| R² | Measures how well the model explains price variation |

Actual results are generated after training and saved in:

`reports/model_metrics.json`

## 🖥️ Application Preview

The Streamlit application provides an interactive interface
where users can:

- Enter housing characteristics.
- Specify geographical coordinates.
- Generate house price predictions.
- View estimated property values.

## 🔮 Future Improvements

- Test additional regression algorithms.
- Perform hyperparameter optimization.
- Implement cross-validation.
- Add feature importance visualizations.
- Improve geographical analysis.
- Deploy the application online.
- Add a more extensive real estate dataset.

## ⚠️ Disclaimer

This project is intended for educational and portfolio purposes.

Predictions are based on the California Housing Dataset
and should not be considered professional real estate
valuations or financial advice.

## 👨‍💻 Author

**Rúben Pádua**

GitHub: https://github.com/ruben42

---

⭐ If you find this project interesting, consider giving
the repository a star!