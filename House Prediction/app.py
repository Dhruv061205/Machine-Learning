import streamlit as st
import requests
import matplotlib.pyplot as plt

st.title("🏠 House Price Predictor")

# 🧾 Input fields (common for both prediction & comparison)
sqft_living = st.number_input("Living Area (sqft)", 500.0, 10000.0, 1000.0)
bedrooms = st.slider("Bedrooms", 1, 10, 3)
bathrooms = st.slider("Bathrooms", 1, 10, 2)
floors = st.selectbox("Floors", [1.0, 2.0, 3.0])
waterfront = st.selectbox("Waterfront", [0, 1])  # 0 = No, 1 = Yes
view = st.slider("View Rating", 0, 4, 0)
sqft_above = st.number_input("Sqft Above Ground", 500.0, 10000.0, 1000.0)
sqft_basement = st.number_input("Sqft Basement", 0.0, 5000.0, 0.0)

payload = {
    "sqft_living": sqft_living,
    "bedrooms": bedrooms,
    "bathrooms": bathrooms,
    "floors": floors,
    "waterfront": waterfront,
    "view": view,
    "sqft_above": sqft_above,
    "sqft_basement": sqft_basement,
}

# =========================
# 1️⃣ Single Prediction
# =========================
st.subheader("🔮 Predict with One Model")

model = st.selectbox("Choose Model", ["Linear Regression", "Random Forest", "XGBoost"])
model_api = "linear" if model == "Linear Regression" else "rf" if model == "Random Forest" else "xgb"

if st.button("Predict Price"):
    try:
        response = requests.post("http://127.0.0.1:8000/predict/", json={**payload, "model": model_api})
        result = response.json()

        if "predicted_price" in result:
            st.success(f"{model} Prediction: ₹{result['predicted_price']}")
        else:
            st.error("Prediction failed. Please check input or model selection.")

    except Exception as e:
        st.error(f"Error: {e}")


# =========================
# 2️⃣ Model Comparison
# =========================
st.subheader("📊 Compare Multiple Models")

compare_models = st.multiselect(
    "Select Models to Compare",
    ["Linear Regression", "Random Forest", "XGBoost"],
    default=["Linear Regression", "Random Forest"]
)

if st.button("Compare Models"):
    predictions = {}
    try:
        for cm in compare_models:
            model_api = "linear" if cm == "Linear Regression" else "rf" if cm == "Random Forest" else "xgb"
            response = requests.post("http://127.0.0.1:8000/predict/", json={**payload, "model": model_api})
            result = response.json()

            if "predicted_price" in result:
                predictions[cm] = result["predicted_price"]

        if predictions:
            st.write("### Comparison Results")
            st.write(predictions)

            # Plot bar chart
            fig, ax = plt.subplots()
            ax.bar(predictions.keys(), predictions.values(), color=["skyblue", "lightgreen", "salmon"])
            ax.set_ylabel("Predicted Price (₹)")
            ax.set_title("Model Comparison")
            st.pyplot(fig)

    except Exception as e:
        st.error(f"Error: {e}")
