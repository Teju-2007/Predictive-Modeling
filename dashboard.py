import streamlit as st
import joblib
import pandas as pd

# Load the trained XGBoost model
# Ensure this filename matches your exported model exactly
model = joblib.load('customer_churn_model_v1.pkl')

st.set_page_config(page_title="Retail Churn AI", page_icon="🛍️")

st.title("🛍️ Retail Customer Churn Predictor")
st.write("This dashboard uses an 88% accurate XGBoost model to predict customer loyalty.")

# --- Sidebar Inputs ---
with st.sidebar:
    st.header("📊 Customer Behavior")
    freq = st.number_input("Total Lifetime Visits", min_value=1, value=10)
    recent_freq = st.number_input("Visits in Last 30 Days", min_value=0, value=2)
    monetary = st.number_input("Total Lifetime Spend (£)", min_value=1.0, value=1200.0)
    tenure = st.number_input("Customer Tenure (Total Days Active)", min_value=1, value=200)
    unique_prods = st.number_input("Unique Products Purchased", min_value=1, value=5)

# --- Feature Engineering (Matching your Training Logic) ---
# 1. Lifespan in Months
lifespan_months = max(tenure / 30, 1)

# 2. Product Diversity
product_diversity = unique_prods / freq if freq > 0 else 0

# 3. Frequency Velocity (Recent vs Average)
avg_monthly_visits = freq / lifespan_months
freq_velocity = recent_freq / avg_monthly_visits if avg_monthly_visits > 0 else 0

# 4. Monetary Momentum (Spend per visit)
monetary_momentum = monetary / freq if freq > 0 else 0

# --- Creating the Input DataFrame ---
# CRITICAL: The columns must be in the EXACT order the error message showed
feature_columns = [
    'Frequency', 
    'Lifespan_Days', 
    'Unique_Products', 
    'Product_Diversity', 
    'Recent_Frequency', 
    'Tenure_Days', 
    'Frequency_Velocity', 
    'Monetary_Momentum'
]

input_data = pd.DataFrame([[
    freq,               # Frequency
    tenure,             # Lifespan_Days
    unique_prods,       # Unique_Products
    product_diversity,  # Product_Diversity
    recent_freq,        # Recent_Frequency
    tenure,             # Tenure_Days (assuming this is same as lifespan)
    freq_velocity,      # Frequency_Velocity
    monetary_momentum   # Monetary_Momentum
]], columns=feature_columns)

# --- Prediction Logic ---
if st.button("Run Churn Analysis"):
    # XGBoost needs the data to look exactly like the training set
    prediction = model.predict(input_data)
    probability = model.predict_proba(input_data)[0][1]
    
    st.divider()
    
    col1, col2 = st.columns(2)
    
    with col1:
        if prediction[0] == 1:
            st.error("🚨 STATUS: AT RISK")
        else:
            st.success("✅ STATUS: LOYAL")
            
    with col2:
        st.metric("Churn Probability", f"{probability:.1%}")

    # Insight Box
    st.info(f"**Data Scientist Note:** The Velocity Score is **{freq_velocity:.2f}**. "
            "A score below 1.0 suggests the customer is shopping less frequently than their historical average.")