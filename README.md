# 🛍️ Online Retail Churn Prediction & Analysis

This project implements a high-performance machine learning pipeline to predict customer churn using the **Online Retail Dataset**. By moving beyond traditional RFM metrics and engineering behavioral "momentum" features, this model achieves professional-grade predictive accuracy.

## 🚀 Performance Summary
* **Initial Baseline Accuracy:** 64%
* **Final Optimized Accuracy:** **88%**
* **Model Architecture:** XGBoost (Extreme Gradient Boosting)
* **Key Achievement:** Successfully identified and mitigated data leakage while improving performance by 24% through advanced feature engineering.

## 🧠 Technical Deep Dive

### 1. Data Processing & Memory Management
* Cleaned and processed over 500,000 transactional records.
* Handled missing `CustomerID` data and filtered extreme outliers in `Quantity` and `UnitPrice` to ensure model stability.
* Aggregated transactional logs into a structured customer-profile feature set.

### 2. Advanced Feature Engineering
To break the 80% accuracy ceiling, I engineered several "Momentum" metrics:
* **Frequency Velocity:** The ratio of recent activity (last 30 days) to historical average activity, detecting "cooling" interest before churn occurs.
* **Monetary Momentum:** Tracking the average spend per visit to identify shifts in customer value.
* **Product Diversity:** The ratio of unique products purchased to total frequency, measuring customer "stickiness."
* **Tenure Tracking:** Calculating the total lifespan of the customer relationship to provide context for inactivity.

### 3. Model Optimization
* **Algorithm Selection:** Transitioned from Random Forest to **XGBoost** to capture complex, non-linear relationships.
* **Hyperparameter Tuning:** Utilized `GridSearchCV` to optimize learning rates and tree depth.
* **Validation:** Used Confusion Matrices and Precision-Recall reports to ensure the model captures the minority "Churn" class effectively (hitting 83% recall for churners).

## 🖥️ Interactive Dashboard
A **Streamlit** dashboard is included to demonstrate the model in a production-like environment. 
* **Real-time Prediction:** Users can input customer stats to get an instant churn probability.
* **Strategic Insights:** The dashboard provides automated business recommendations (e.g., "Offer VIP Early Access" vs. "Win-back Discount") based on the churn risk.

## 🛠️ Setup and Installation
1.  **Clone the Repository:**
    ```bash
    git clone [https://github.com/Teju-2007/Munshot_assignment.git](https://github.com/Teju-2007/Predictive-Modeling.git)
    ```
2.  **Install Dependencies:**
    ```bash
    pip install pandas streamlit xgboost joblib scikit-learn
    ```
3.  **Run the Dashboard:**
    ```bash
    streamlit run dashboard.py
    ```