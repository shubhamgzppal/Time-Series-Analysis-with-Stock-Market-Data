import streamlit as st
import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
from prophet import Prophet
from statsmodels.tsa.arima.model import ARIMA
from statsmodels.tsa.statespace.sarimax import SARIMAX
from keras.models import load_model
from sklearn.preprocessing import MinMaxScaler
from sklearn.metrics import mean_squared_error
import pickle
from concurrent.futures import ThreadPoolExecutor
import timeit

# Load pretrained models function (caching models for faster access)
@st.cache_resource  # Cache model loading to avoid reloading every time
def load_pretrained_models():
    try:
        with open("time_series_models.pkl", "rb") as f:
            models_dict = pickle.load(f)
        lstm_model = load_model("lstm_model.h5")
        with open("scaler.pkl", "rb") as f:
            scaler = pickle.load(f)
        return models_dict["arima"], models_dict["sarima"], models_dict["prophet"], lstm_model, scaler
    except Exception as e:
        st.warning(f"Pretrained models not found or failed to load: {e}")
        return None, None, None, None, None

# Optimized forecast with ARIMA
def forecast_arima_pretrained(model_fit, steps=30):
    forecast_result = model_fit.forecast(steps=steps)  # Use forecast instead of get_forecast
    return forecast_result

# Optimized forecast with SARIMA
def forecast_sarima_pretrained(model_fit, steps=30):
    forecast_result = model_fit.forecast(steps=steps)
    return forecast_result

# Optimized forecast with Prophet
def forecast_prophet_pretrained(model, periods=30):
    future = model.make_future_dataframe(periods=periods)
    forecast = model.predict(future)
    return forecast[['ds', 'yhat']].set_index('ds')

# Optimized forecast with LSTM
def forecast_lstm_pretrained(model, data, scaler, time_step=60):
    scaled_data = scaler.transform(data.values.reshape(-1, 1))
    X_test = [scaled_data[i:i + time_step, 0] for i in range(len(scaled_data) - time_step)]
    X_test = np.array(X_test).reshape(len(X_test), time_step, 1)

    pred_scaled = model.predict(X_test)
    pred = scaler.inverse_transform(pred_scaled)
    return pred

# Function to run all models concurrently
def run_forecasts(models, data, steps):
    arima_fit, sarima_fit, prophet_model, lstm_model, scaler = models
    
    with ThreadPoolExecutor() as executor:
        # Submitting forecasting jobs
        future_arima = executor.submit(forecast_arima_pretrained, arima_fit, steps)
        future_sarima = executor.submit(forecast_sarima_pretrained, sarima_fit, steps)
        future_prophet = executor.submit(forecast_prophet_pretrained, prophet_model, periods=steps)
        future_lstm = executor.submit(forecast_lstm_pretrained, lstm_model, data['Close'], scaler, time_step=60)
        
        # Collecting results from parallel executions
        arima_forecast = future_arima.result()
        sarima_forecast = future_sarima.result()
        prophet_forecast = future_prophet.result()
        lstm_forecast = future_lstm.result()

    return arima_forecast, sarima_forecast, prophet_forecast, lstm_forecast

# Your Streamlit UI
st.title("📈 Stock Market Forecasting Dashboard")

uploaded_file = st.file_uploader("Upload your stock CSV file (must include 'Date' and 'Close' columns)", type=["csv"])

if uploaded_file:
    data = pd.read_csv(uploaded_file)
    if 'Date' not in data.columns or 'Close' not in data.columns:
        st.error("CSV must contain 'Date' and 'Close' columns")
        st.stop()
    
    data['Date'] = pd.to_datetime(data['Date'])
    data.set_index('Date', inplace=True)
    st.write("### Raw Data Preview", data.tail())
    st.line_chart(data['Close'])

    # Load pretrained models
    arima_fit, sarima_fit, prophet_model, lstm_model, scaler = load_pretrained_models()
    
    if arima_fit is None:
        st.warning("Pretrained models not available. Switch to 'Train New Model'.")

    # Forecast Horizon slider
    steps = st.slider("Forecast Horizon (days)", 7, 90, 30)

    # Run forecasts when button is clicked
    if st.button("Run Forecast"):
        if arima_fit and sarima_fit and prophet_model and lstm_model:
            # Running forecasts in parallel
            start_time = timeit.default_timer()
            forecasts = run_forecasts(
                (arima_fit, sarima_fit, prophet_model, lstm_model, scaler), 
                data, 
                steps
            )
            elapsed_time = timeit.default_timer() - start_time
            st.write(f"Forecasting took {elapsed_time:.2f} seconds")

            arima_forecast, sarima_forecast, prophet_forecast, lstm_forecast = forecasts
            
            # Plot results and metrics
            # ARIMA
            full_arima = pd.concat([data['Close'], arima_forecast])
            st.line_chart(full_arima)
            rmse_arima = np.sqrt(mean_squared_error(data['Close'][-steps:], arima_forecast[:steps]))
            st.metric(label="ARIMA RMSE", value=f"{rmse_arima:.4f}")

            # SARIMA
            full_sarima = pd.concat([data['Close'], sarima_forecast])
            st.line_chart(full_sarima)
            rmse_sarima = np.sqrt(mean_squared_error(data['Close'][-steps:], sarima_forecast[:steps]))
            st.metric(label="SARIMA RMSE", value=f"{rmse_sarima:.4f}")

            # Prophet
            prophet_combined = pd.concat([data['Close'], prophet_forecast['yhat'][-steps:]])
            st.line_chart(prophet_combined)
            rmse_prophet = np.sqrt(mean_squared_error(data['Close'][-steps:], prophet_forecast['yhat'][-steps:]))
            st.metric(label="Prophet RMSE", value=f"{rmse_prophet:.4f}")

            # LSTM
            fig, ax = plt.subplots(figsize=(10, 5))
            actual_lstm = data['Close'][-len(lstm_forecast):]
            ax.plot(actual_lstm.index.to_numpy(), actual_lstm.values, label='Actual')
            ax.plot(actual_lstm.index.to_numpy(), lstm_forecast.flatten(), label='Forecast')
            ax.set_title("LSTM Forecast")
            ax.legend()
            st.pyplot(fig)
                      
            rmse_lstm = np.sqrt(mean_squared_error(np.asarray(actual_lstm.values), np.asarray(lstm_forecast).flatten()))
            st.metric(label="LSTM RMSE", value=f"{rmse_lstm:.4f}")


else:
    st.info("📤 Please upload a CSV file with 'Date' and 'Close' columns to begin.")
