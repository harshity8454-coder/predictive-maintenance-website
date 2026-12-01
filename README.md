# Predictive Maintenance Dashboard
## Machine Failure Prediction Using Random Forest

Live Link :-  https://predictive-maintenance-website-k3z9.onrender.com

### 1. Project Overview
Predictive Maintenance is a machine learning-based project that predicts whether an industrial machine is likely to fail based on its operating conditions and sensor data.

The project uses a **Random Forest Classifier** to analyze machine parameters and predict possible machine failures. A Flask-based web application provides a simple dashboard where users can enter machine details and get predictions.

### 2. Objectives
- Predict industrial machine failures before they happen.
- Reduce unexpected machine breakdowns.
- Improve machine reliability and performance.
- Support better maintenance planning.
- Understand machine learning applications in industries.

### 3. Technologies Used
- **Python:** Main programming language.
- **Pandas:** Data handling and analysis.
- **NumPy:** Numerical operations.
- **Scikit-learn:** Machine learning model training.
- **Random Forest:** Machine failure prediction algorithm.
- **Flask:** Backend web framework.
- **HTML and CSS:** Frontend design.
- **Joblib:** Saving and loading the trained model.
- **UCI AI4I 2020 Dataset:** Industrial predictive maintenance dataset.

### 4. Dataset
This project uses the AI4I 2020 Predictive Maintenance Dataset.

The dataset contains 10,000 records and 12 columns, including machine operating conditions and failure information.

Important input features:
- Machine Type
- Air Temperature
- Process Temperature
- Rotational Speed
- Torque
- Tool Wear

The target variable is Machine Failure.

### 5. Machine Learning Algorithm
The project uses the Random Forest Classifier.

Random Forest is an ensemble learning algorithm that combines multiple decision trees to make a final prediction.

It is used because:
- It can handle complex data.
- It works well with different types of features.
- It reduces overfitting compared with a single decision tree.
- It provides reliable classification results.

### 6. Project Features
- User-friendly web dashboard.
- Input fields for machine operating parameters.
- Machine failure prediction.
- Prediction result displayed on the website.
- Model performance information.
- Trained machine learning model integration.

### 7. Project Workflow
1. Collect the industrial machine dataset.
2. Perform data preprocessing.
3. Explore and analyze the dataset.
4. Split the data into training and testing sets.
5. Train the Random Forest model.
6. Evaluate model performance.
7. Save the trained model using Joblib.
8. Integrate the model with Flask.
9. Display predictions through the web dashboard.

### 8. Project Structure

```text
predictive-maintenance-website/
│
├── app.py
├── train_model.py
├── model.pkl
├── metrics.json
├── requirements.txt
├── README.md
│
├── templates/
│   ├── base.html
│   ├── index.html
│   └── performance.html
│
└── .gitignore
```

### 9. Installation and Setup

**Step 1: Clone the repository**

```bash
git clone YOUR_GITHUB_REPOSITORY_URL
```

**Step 2: Open the project folder**

```bash
cd predictive-maintenance-website
```

**Step 3: Install the required libraries**

```bash
pip install -r requirements.txt
```

**Step 4: Run the Flask application**

```bash
python app.py
```

**Step 5: Open the website**

Open your browser and visit:

```text
http://127.0.0.1:5000/
```

### 10. Expected Output
The application allows users to enter machine parameters such as machine type, air temperature, process temperature, rotational speed, torque, and tool wear.

Based on these values, the trained Random Forest model predicts whether the machine is likely to fail.

### 11. Applications
- Manufacturing industries
- Industrial equipment monitoring
- Machine maintenance planning
- Production plants
- Industrial automation

### 12. Future Scope
- Real-time sensor data integration.
- IoT-based machine monitoring.
- More machine learning algorithms.
- Cloud deployment.
- Failure prediction notifications.
- Improved dashboard visualizations.

### 13. Conclusion
This project demonstrates how machine learning can be used for predictive maintenance in industries. By predicting possible machine failures, it can help reduce downtime, improve productivity, and support better maintenance decisions.

---

**Project Type:** Machine Learning + Web Development  
**Algorithm:** Random Forest Classifier  
**Backend:** Flask  
**Dataset:** AI4I 2020 Predictive Maintenance Dataset
