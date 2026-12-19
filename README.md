# Student Performance Prediction Using Linear Regression

## Overview
This is a beginner-level Machine Learning project based on **Supervised Learning**, using the Linear Regression algorithm to predict a student's final academic score (G3).

The model predicts the final score based on multiple factors, including:

- Health
- Study Time
- Extra Paid Classes
- Nursery Education
- First Period Grade (G1)
- Second Period Grade (G2)

The main objective is to understand how different student-related factors contribute to academic performance and how Machine Learning can be used to make predictions based on historical data.

## Technologies & Libraries Used
- Python
- NumPy
- Pandas
- Matplotlib
- Scikit-learn

## Machine Learning Concepts Implemented
- **Supervised Learning:** Training a model using labelled data.
- **Linear Regression:** Predicting continuous numerical values.
- **Label Encoding:** Converting categorical values (Yes/No) into numerical representations.
- **Feature Scaling:** Using StandardScaler to normalize input features.
- **Model Evaluation:** Evaluating predictions using:
  - MAE (Mean Absolute Error)
  - MSE (Mean Squared Error)
  - RMSE (Root Mean Squared Error)
  - R² Score

## How the Model Works

1. Loads student records from `student_data.csv`.
2. Selects relevant features for prediction.
3. Converts categorical columns into numerical values using LabelEncoder.
4. Applies StandardScaler to scale the input features.
5. Trains a Linear Regression model.
6. Accepts student details as input.
7. Predicts the student's final grade (G3).
8. Evaluates model performance using regression metrics.
9. Visualizes the actual grade distribution and compares actual vs predicted scores.

## Data Visualization

The project includes two visualizations:

**1. Grade Distribution Histogram**

Displays the distribution of students' final grades (G3), helping understand the overall score distribution.

**2. Actual vs Predicted Scatter Plot**

Compares actual student grades with the grades predicted by the model.

The red diagonal line represents perfect predictions. Points closer to this line indicate more accurate predictions.

## Model Evaluation

The model's performance is evaluated using four metrics:

| Metric | Purpose |
|---|---|
| MAE | Average absolute prediction error |
| MSE | Average squared prediction error |
| RMSE | Square root of the average squared error |
| R² Score | Measures the proportion of variance explained by the model |

## Project Structure

```text
Student-Performance-Prediction/
│
├── student_data.csv
├── main.py
└── README.md
```

## How to Run the Project

**1. Clone the repository**

```bash
git clone YOUR_REPOSITORY_URL
```

**2. Navigate to the project folder**

```bash
cd Student-Performance-Prediction
```

**3. Install the required libraries**

```bash
pip install numpy pandas matplotlib scikit-learn
```

**4. Run the Python file**

```bash
python main.py
```

## Learning Outcome

Through this project, I explored the fundamentals of supervised machine learning, including data preprocessing, feature selection, model training, prediction, evaluation metrics, and data visualization.

This project is part of my journey towards learning Data Science and Machine Learning.
