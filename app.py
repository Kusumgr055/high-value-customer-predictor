import streamlit as st
import joblib
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt

# Page config
st.set_page_config(page_title="Customer Predictor", layout="centered")

# Custom CSS
st.markdown("""
    <style>
    .main {
        background: linear-gradient(to right, #0f2027, #203a43, #2c5364);
        color: white;
    }
    .stButton>button {
        background-color: #00c6ff;
        color: white;
        border-radius: 10px;
        height: 3em;
        width: 100%;
        font-size: 16px;
    }
    </style>
""", unsafe_allow_html=True)

# Load model + features
model = joblib.load("model.pkl")
features = joblib.load("features.pkl")

# Title
st.markdown("<h1 style='text-align: center; color: #4FC3F7;'>🛍️ High Value Customer Predictor</h1>", unsafe_allow_html=True)
st.markdown("<p style='text-align: center;'>Predict which customers are likely to make high-value purchases</p>", unsafe_allow_html=True)

st.divider()

# Layout
col1, col2 = st.columns(2)

with col1:
    age = st.number_input("Age", 18, 100)
    total_purchases = st.number_input("Total Purchases", 0)
    avg_order_value = st.number_input("Avg Order Value", 0.0)
    account_age_months = st.number_input("Account Age (months)", 0)

with col2:
    days_since_last_purchase = st.number_input("Days Since Last Purchase", 0)
    email_opens = st.number_input("Email Opens", 0)
    bounce_rate = st.number_input("Bounce Rate (0-1)", 0.0)
    avg_review_rating = st.number_input("Avg Review Rating", 0.0)
    product_reviews_count = st.number_input("Product Reviews Count", 0)

# Dropdowns
customer_segment = st.selectbox("Customer Segment", ["Silver", "Gold", "Platinum"])
device_type = st.selectbox("Device Type", ["Mobile", "Tablet"])
country = st.selectbox("Country", ["India", "USA", "UK", "Germany"])

st.divider()

# Predict
if st.button("🚀 Predict Customer Value"):

    # Create full feature dictionary
    input_dict = {feature: 0 for feature in features}

    # Fill numerical inputs
    input_dict['age'] = age
    input_dict['total_purchases'] = total_purchases
    input_dict['avg_order_value'] = avg_order_value
    input_dict['days_since_last_purchase'] = days_since_last_purchase
    input_dict['account_age_months'] = account_age_months
    input_dict['email_opens'] = email_opens
    input_dict['bounce_rate'] = bounce_rate
    input_dict['avg_review_rating'] = avg_review_rating
    input_dict['product_reviews_count'] = product_reviews_count

    # Encode categorical
    if f'customer_segment_{customer_segment}' in input_dict:
        input_dict[f'customer_segment_{customer_segment}'] = 1

    if f'device_type_{device_type}' in input_dict:
        input_dict[f'device_type_{device_type}'] = 1

    if f'country_{country}' in input_dict:
        input_dict[f'country_{country}'] = 1

    # Convert to DataFrame
    input_df = pd.DataFrame([input_dict])
    input_df = input_df[features]

    # Prediction
    prediction = model.predict(input_df)
    probability = model.predict_proba(input_df)[0][1]

    st.divider()

    # Result
    if prediction[0] == 1:
        st.markdown("## 🟢 High Value Customer 💰")
        st.balloons()
    else:
        st.markdown("## 🔴 Low Value Customer")

    # Probability
    st.write(f"🔢 Probability of High Value Purchase: **{probability*100:.1f}%**")

    st.info("💡 Customers with high spending, engagement, and recent activity are more likely to purchase.")

    st.divider()

    # Feature Importance
    st.subheader("📊 Top Feature Importance")

    importances = model.feature_importances_
    filtered = [(f, imp) for f, imp in zip(features, importances) if f != "customer_id"]
    feature_names, importances = zip(*filtered)

    indices = np.argsort(importances)[-10:]

    fig1, ax1 = plt.subplots()
    ax1.barh(range(len(indices)), np.array(importances)[indices])
    ax1.set_yticks(range(len(indices)))
    ax1.set_yticklabels([feature_names[i] for i in indices])
    ax1.set_title("Top Influential Features")

    st.pyplot(fig1)

    # Probability graph
    st.subheader("📈 Prediction Confidence")

    fig2, ax2 = plt.subplots()
    ax2.bar(["Low Value", "High Value"], [1 - probability, probability])
    ax2.set_ylabel("Probability")

    st.pyplot(fig2)

    # Insights
    st.success("""
    📊 Insight:
    - High avg order value customers are most likely to convert  
    - Recent buyers have higher probability  
    - High engagement (email opens) improves conversion  
    """)