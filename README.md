# House Price Prediction Using Machine Learning

## Project Overview

This project predicts house prices using machine learning algorithms based on the King County House Sales dataset.

The project implements and compares two regression models:

- Linear Regression
- Artificial Neural Network (ANN)

A Streamlit web application allows users to enter house information, select a trained model, and receive an estimated house price.

## Project Objectives

- Explore and understand the housing dataset.
- Perform data cleaning and preprocessing.
- Develop Linear Regression and ANN models.
- Evaluate model performance using regression metrics.
- Compare the performance of both models.
- Build a web application for house price prediction.

## Dataset

The project uses the King County House Sales dataset.

The prediction is based on eight features:

| Feature | Description |
|---|---|
| bedrooms | Number of bedrooms |
| bathrooms | Number of bathrooms |
| sqft_living | Living area in square feet |
| sqft_lot | Lot area in square feet |
| floors | Number of floors |
| condition | Overall house condition |
| grade | Construction and design grade |
| house_age_at_sale | Age of the house at the time of sale |

**Target variable:** `price`

## Machine Learning Models

### 1. Linear Regression

A supervised machine learning algorithm used as a baseline model to predict house prices based on the relationship between input features and the target price.

### 2. Artificial Neural Network (ANN)

An ANN model developed using Scikit-learn's `MLPRegressor`.

The selected architecture contains one hidden layer with 32 neurons. StandardScaler is used to scale the input features and target values.

## Model Evaluation

Both models are evaluated using:

- MAE (Mean Absolute Error)
- MSE (Mean Squared Error)
- RMSE (Root Mean Squared Error)
- R² Score (Coefficient of Determination)

The models are compared using the same test dataset.

## Technologies Used

- Python
- Pandas
- NumPy
- Matplotlib
- Seaborn
- Scikit-learn
- Streamlit
- Pickle
- Jupyter Notebook

## Project Structure

```text
House Price Prediction_Project/
│
├── app.py
│
├── data/
│   └── data_cleaned.csv
│
├── models/
│   ├── linear_model.pkl
│   ├── ann_model.pkl
│   └── ann_original.pkl
│
├── notebooks/
│   ├── 01_Data_Cleaning_and_EDA.ipynb
│   ├── 02_Linear_Regression.ipynb
│   ├── 03_ANN_Model.ipynb
│   └── 04_Model_Comparison_Prediction.ipynb
│
├── results/
│
└── README.md
```

## Installation and Setup

### 1. Clone the repository

```bash
git clone https://github.com/sutheavy22/House-Price-Prediction_ML_Project.git
```

### 2. Navigate to the project folder

```bash
cd "House Price Prediction_Project"
```

### 3. Install dependencies

```bash
pip install pandas numpy matplotlib seaborn scikit-learn streamlit jupyter
```

### 4. Run the Streamlit application

```bash
python -m streamlit run app.py
```

The application will open in your web browser.

## How to Use the Application

1. Open the House Price Prediction web application.
2. Select a prediction model from Model Settings.
3. Enter the house information.
4. Click **Predict House Price**.
5. View the estimated house price.
6. Compare the predictions from Linear Regression and ANN.

## Application Architecture

The application uses Streamlit to provide the user interface and execute the Python prediction logic.

The application loads the trained machine learning models from Pickle files. When a user submits house information, the application processes the input, generates predictions, and displays the results.

## Limitations

- Predictions are based on historical King County housing data.
- Estimated prices may not represent current market values.
- Model performance depends on the quality and characteristics of the training dataset.

## Conclusion

This project demonstrates how machine learning regression algorithms can be used to estimate house prices. It also provides a simple web application that allows users to interact with trained models and compare their predictions.
