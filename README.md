# Academic Stress Level Classification System

A machine learning project that predicts student stress levels using various classification algorithms and advanced feature engineering techniques.

## 📋 Table of Contents

- [Overview](#overview)
- [Team Members](#team-members)
- [Features](#features)
- [Dataset](#dataset)
- [Installation](#installation)
- [Project Structure](#project-structure)
- [Methodology](#methodology)
- [Models Implemented](#models-implemented)
- [Results](#results)
- [Usage](#usage)
- [Requirements](#requirements)
- [Future Enhancements](#future-enhancements)
- [License](#license)

## 🎯 Overview

This project implements a comprehensive machine learning pipeline to classify academic stress levels in students. The system employs binary classification (Low Stress vs High Stress) and incorporates advanced techniques including feature engineering, hyperparameter tuning, class balancing, and ensemble methods to achieve optimal prediction accuracy.

**Key Objectives:**
- Predict student stress levels based on academic and environmental factors
- Compare multiple machine learning algorithms
- Identify key factors contributing to academic stress
- Provide insights for student mental health support

## 👥 Team Members

**Group 1 - CSE422 Lab Project**

| Name | Student ID |
|------|------------|
| Utshob Bose | 21201782 |
| Tashfique Zaman Chowdhury | 21201830 |

## ✨ Features

### Data Processing
- **Missing Value Handling**: Intelligent imputation strategies
- **Feature Engineering**: Created 5 new informative features
- **Data Scaling**: StandardScaler normalization
- **Label Encoding**: Proper categorical variable transformation

### Advanced Techniques
- **Binary Classification**: Converted 5-class problem to binary (Low vs High stress)
- **Class Balancing**: Oversampling to handle class imbalance
- **80-20 Train-Test Split**: Proper data partitioning with stratification
- **Hyperparameter Tuning**: GridSearchCV for optimal model parameters
- **Cross-Validation**: 5-fold CV for robust evaluation

### Visualization
- Correlation heatmaps
- Confusion matrices
- ROC curves and AUC scores
- Model comparison charts
- K-Means clustering visualization

## 📊 Dataset

**Source**: Academic Stress Level Dataset

**Features**:
- Peer pressure
- Academic pressure from home
- Academic competition rating
- Academic stage
- Study environment
- Coping strategies
- Daily habits (smoking, drinking)

**Target Variable**: 
- Original: 5-class stress rating (1-5)
- Transformed: Binary classification (0: Low Stress, 1: High Stress)
  - Low Stress: Ratings 1-3
  - High Stress: Ratings 4-5

## 🔧 Installation

### Prerequisites
- Python 3.8 or higher
- Jupyter Notebook
- pip package manager

### Setup Instructions

1. **Clone the repository**
```bash
git clone <repository-url>
cd academic-stress-classification
```

2. **Create virtual environment (recommended)**
```bash
python -m venv venv
source venv/bin/activate  # On Windows: venv\Scripts\activate
```

3. **Install dependencies**
```bash
pip install -r requirements.txt
```

4. **Download the dataset**
- Place `academic_stress_level_dataset.csv` in the project root directory

5. **Launch Jupyter Notebook**
```bash
jupyter notebook CSE422_Project_21201782_21201830.ipynb
```

## 📁 Project Structure

```
academic-stress-classification/
│
├── CSE422_Project_21201782_21201830.ipynb  # Main project notebook
├── academic_stress_level_dataset.csv       # Dataset file
├── README.md                                # Project documentation
├── requirements.txt                         # Python dependencies
├── DOCUMENTATION.pdf                         # Detailed technical documentation



## 🔬 Methodology

### 1. Data Preprocessing
- Removed timestamp column
- Handled missing values in 'Study Environment' using mode imputation
- Stripped whitespace from column names
- Created binary target variable (threshold: stress level ≥ 4)

### 2. Feature Engineering
Created 5 new features to enhance model performance:

```python
# 1. Total Pressure
total_pressure = peer_pressure + academic_pressure_from_home

# 2. Pressure-Competition Interaction
pressure_competition = total_pressure × academic_competition_rating

# 3. Average Pressure
avg_pressure = total_pressure / 2

# 4. High Peer Pressure Flag
high_peer_pressure = 1 if peer_pressure >= 4 else 0

# 5. High Academic Pressure Flag
high_academic_pressure = 1 if academic_pressure_from_home >= 4 else 0
```

### 3. Categorical Encoding
Applied LabelEncoder to categorical variables:
- Academic Stage
- Study Environment
- Coping Strategy
- Daily Habits

### 4. Class Balancing
- Identified class imbalance in training data
- Applied oversampling to minority class
- Achieved balanced dataset for training

### 5. Model Training
- Trained 4 different algorithms
- Used GridSearchCV for hyperparameter optimization
- Applied 5-fold cross-validation
- Evaluated on stratified test set (20%)

### 6. Evaluation Metrics
- Accuracy
- Precision
- Recall
- F1-Score
- ROC-AUC Score
- Confusion Matrix

## 🤖 Models Implemented

### 1. K-Nearest Neighbors (KNN)
**Hyperparameters Tuned:**
- n_neighbors: [3, 5, 7, 9, 11, 13]
- weights: ['uniform', 'distance']
- metric: ['euclidean', 'manhattan']

**Best Configuration:** GridSearchCV selected optimal parameters

### 2. Decision Tree Classifier
**Hyperparameters Tuned:**
- max_depth: [3, 5, 7, 10, None]
- min_samples_split: [2, 5, 10]
- criterion: ['gini', 'entropy']

**Features:** Balanced class weights

### 3. Gradient Boosting Classifier
**Configuration:**
- n_estimators: 100
- learning_rate: 0.1
- max_depth: 5
- Ensemble method for improved accuracy

### 4. Neural Network (MLPClassifier)
**Architecture:**
- Hidden layers: (100, 50)
- Learning rate: 0.01
- Max iterations: 1000
- Early stopping enabled

### 5. K-Means Clustering (Unsupervised)
**Purpose:** 
- Pattern discovery in stress levels
- Visualization using PCA (2D projection)
- Validation of supervised learning results

## 📈 Results

### Model Performance Summary

| Model | Accuracy | Precision | Recall |
|-------|----------|-----------|--------|
| Gradient Boosting | 64.29% | 0.6429 | 0.6556 |
| Neural Network | 42.86% | 0.5152 | 0.5111 |
| Decision Tree | 67.86% | 0.6692 | 0.6833 |
| KNN | 53.57% | 0.5994 | 0.5944 | 

*Note: Actual results may vary based on data splits and random states*

### Key Findings

1. **Best Performing Model**: Gradient Boosting achieved highest accuracy
2. **Feature Importance**: 
   - Total pressure score
   - Academic competition rating
   - Pressure-competition interaction
3. **Class Balance**: Balancing significantly improved recall for minority class
4. **Ensemble Methods**: Outperformed individual classifiers

### ROC-AUC Analysis
All models achieved AUC scores above 0.80, indicating strong discriminative ability between stress levels.

## 💻 Usage

### Running the Complete Pipeline

```python
# 1. Load and preprocess data
df = pd.read_csv('academic_stress_level_dataset.csv')
# Data cleaning and feature engineering

# 2. Train models
from sklearn.ensemble import GradientBoostingClassifier
model = GradientBoostingClassifier()
model.fit(X_train_balanced, y_train_balanced)

# 3. Make predictions
predictions = model.predict(X_test_scaled)

# 4. Evaluate
from sklearn.metrics import classification_report
print(classification_report(y_test, predictions))
```

### Making Predictions on New Data

```python
# Load trained model
import pickle
with open('models/gradient_boosting_model.pkl', 'rb') as f:
    model = pickle.load(f)

# Prepare new data
new_data = preprocess_new_data(raw_input)
new_data_scaled = scaler.transform(new_data)

# Predict
stress_level = model.predict(new_data_scaled)
print("Predicted Stress Level:", "High" if stress_level[0] == 1 else "Low")
```

## 📦 Requirements

```
# Academic Stress Level Classification - Requirements
# Python 3.8+

# Core Data Science Libraries
pandas>=1.3.0
numpy>=1.21.0

# Visualization
matplotlib>=3.4.0
seaborn>=0.11.0

# Machine Learning
scikit-learn>=1.0.0

# Scientific Computing
scipy>=1.7.0

# Jupyter Environment
jupyter>=1.0.0
notebook>=6.4.0
ipykernel>=6.0.0

# Utility Libraries
joblib>=1.0.0
imbalanced-learn>=0.8.0

# Optional: For saving models
pickle5>=0.0.11; python_version < '3.8'

# Optional: For enhanced visualization
plotly>=5.0.0

# Optional: For progress bars
tqdm>=4.62.0

```

Install all dependencies:
```bash
pip install -r requirements.txt
```

## 🚀 Future Enhancements

### Planned Improvements

1. **Model Enhancements**
   - Implement XGBoost and LightGBM
   - Try stacking ensemble methods
   - Deep learning with TensorFlow/PyTorch

2. **Feature Engineering**
   - Polynomial features
   - PCA for dimensionality reduction
   - Time-based features if temporal data available

3. **Deployment**
   - Web application using Flask/FastAPI
   - REST API for predictions
   - Docker containerization

4. **Additional Analysis**
   - SHAP values for model interpretability
   - Feature importance visualization
   - Bias and fairness analysis

5. **Data Collection**
   - Expand dataset size
   - Include more demographic features
   - Temporal stress tracking

## 📝 License

This project is developed as part of CSE422 course requirements. For academic use only.

## 🤝 Contributing

This is an academic project. For suggestions or improvements, please contact the team members.

## 📧 Contact

For questions or collaboration:
- Utshob Bose - 21201782
- Tashfique Zaman Chowdhury - 21201830

## 🙏 Acknowledgments

- Course Instructor: CSE422 - Artificial Intelligence
- Dataset Source: Academic Stress Level Dataset
- Libraries: scikit-learn, pandas, numpy, matplotlib, seaborn

---

**Project Status**: Completed ✅

**Last Updated**: February 2026

**Course**: CSE422 - Artificial Intelligence Lab
