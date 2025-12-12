import streamlit as st
import pandas as pd
import numpy as np
import pickle
import json

st.set_page_config(layout='wide')
st.title('Netflix Customer Churn Prediction')

# Load the trained model
@st.cache_resource
def load_model():
    with open('rf_model.pkl', 'rb') as file:
        model = pickle.load(file)
    return model

# Load feature columns
@st.cache_resource
def load_feature_columns():
    with open('feature_columns.json', 'r') as file:
        features = json.load(file)
    return features

model = load_model()
feature_columns = load_feature_columns()

st.sidebar.header('Customer Details for Prediction')

# Function to get user input
def get_user_input():
    age = st.sidebar.slider('Age', 18, 70, 30)
    gender = st.sidebar.selectbox('Gender', ['Male', 'Female', 'Other'])
    subscription_type = st.sidebar.selectbox('Subscription Type', ['Basic', 'Standard', 'Premium'])
    watch_hours = st.sidebar.slider('Watch Hours', 0.0, 120.0, 10.0)
    last_login_days = st.sidebar.slider('Last Login Days', 0, 60, 15)
    region = st.sidebar.selectbox('Region', ['Africa', 'Europe', 'Asia', 'Oceania', 'South America', 'North America'])
    device = st.sidebar.selectbox('Device', ['TV', 'Mobile', 'Laptop', 'Desktop', 'Tablet'])
    monthly_fee = st.sidebar.selectbox('Monthly Fee', [8.99, 13.99, 17.99]) # Assuming these are the main fees based on EDA
    avg_watch_time_per_day = st.sidebar.slider('Average Watch Time per Day', 0.0, 100.0, 0.5)
    favorite_genre = st.sidebar.selectbox('Favorite Genre', ['Action', 'Sci-Fi', 'Drama', 'Horror', 'Romance', 'Comedy', 'Documentary'])

    data = {
        'age': age,
        'gender': gender,
        'subscription_type': subscription_type,
        'watch_hours': watch_hours,
        'last_login_days': last_login_days,
        'region': region,
        'device': device,
        'monthly_fee': monthly_fee,
        'avg_watch_time_per_day': avg_watch_time_per_day,
        'favorite_genre': favorite_genre
    }
    return pd.DataFrame(data, index=[0])

input_df = get_user_input()

# Display user input
st.subheader('User Input:')
st.write(input_df)

# Preprocess user input to match model's expected features
def preprocess_input(input_data, feature_cols):
    # Create a DataFrame with all expected columns initialized to 0
    processed_input = pd.DataFrame(0, index=[0], columns=feature_cols)

    # Fill in numerical features directly
    for col in ['age', 'watch_hours', 'last_login_days', 'monthly_fee', 'avg_watch_time_per_day']:
        if col in input_data.columns and col in processed_input.columns:
            processed_input[col] = input_data[col]

    # One-hot encode categorical features
    categorical_cols_mapping = {
        'gender': {'Male': 'gender_Male', 'Female': 'gender_Female', 'Other': 'gender_Other'},
        'subscription_type': {'Basic': 'subscription_type_Basic', 'Standard': 'subscription_type_Standard', 'Premium': 'subscription_type_Premium'},
        'region': {'Africa': 'region_Africa', 'Europe': 'region_Europe', 'Asia': 'region_Asia', 'Oceania': 'region_Oceania', 'South America': 'region_South America', 'North America': 'region_North America'},
        'device': {'TV': 'device_TV', 'Mobile': 'device_Mobile', 'Laptop': 'device_Laptop', 'Desktop': 'device_Desktop', 'Tablet': 'device_Tablet'},
        # Assuming payment_method is part of categorical_cols in the original model
        # Based on the original notebook, payment_method was one-hot encoded with drop_first=True
        # So we need to handle specific payment methods.
        'payment_method': {'Credit Card': 'payment_method_Credit Card', 'Debit Card': 'payment_method_Debit Card', 'Gift Card': 'payment_method_Gift Card', 'PayPal': 'payment_method_PayPal', 'Crypto': 'payment_method_Crypto'},
        'favorite_genre': {'Action': 'favorite_genre_Action', 'Sci-Fi': 'favorite_genre_Sci-Fi', 'Drama': 'favorite_genre_Drama', 'Horror': 'favorite_genre_Horror', 'Romance': 'favorite_genre_Romance', 'Comedy': 'favorite_genre_Comedy', 'Documentary': 'favorite_genre_Documentary'}
    }
    
    for original_col, mapping in categorical_cols_mapping.items():
        if original_col in input_data.columns:
            value = input_data[original_col].iloc[0]
            encoded_col = mapping.get(value) # Get the full encoded column name
            
            # Correctly handle 'drop_first=True' for gender, subscription_type, region, device, payment_method, favorite_genre
            # If the value corresponds to the dropped first category, no column will be set to 1.
            # For 'gender', 'Female' was dropped. If input is 'Female', gender_Male and gender_Other remain 0.
            # For 'subscription_type', 'Basic' was dropped. If input is 'Basic', sub_Premium and sub_Standard remain 0.
            
            # Specifically set the one-hot encoded column to 1 if it exists in feature_cols
            if encoded_col and encoded_col in processed_input.columns:
                processed_input[encoded_col] = 1
    
    # Drop any 'gender_Female', 'subscription_type_Basic' etc. if they are explicitly part of feature_columns but not the dropped ones
    # This ensures consistency with how `pd.get_dummies(..., drop_first=True)` works.
    # For instance, if 'gender_Female' is implied by 'gender_Male'=0 and 'gender_Other'=0, we don't need a 'gender_Female' column.
    # The feature_columns from X_train will already reflect the dropped columns, so we just need to ensure the logic above sets the correct ones to 1.
    
    return processed_input[feature_cols] # Ensure the order and presence of columns matches training

processed_input_df = preprocess_input(input_df, feature_columns)

# Make prediction
if st.sidebar.button('Predict Churn'):
    prediction = model.predict(processed_input_df)
    prediction_proba = model.predict_proba(processed_input_df)[:, 1]

    st.subheader('Prediction Result:')
    if prediction[0] == 1:
        st.error(f"This customer is likely to CHURN with a probability of {prediction_proba[0]:.2f}")
    else:
        st.success(f"This customer is likely NOT to CHURN with a probability of {1 - prediction_proba[0]:.2f}")

    st.subheader('Prediction Probability:')
    st.write(f"Churn Probability: {prediction_proba[0]:.2f}")
    st.write(f"No Churn Probability: {1 - prediction_proba[0]:.2f}")
