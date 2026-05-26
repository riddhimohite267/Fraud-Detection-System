import streamlit as st
import pandas as pd
import numpy as np
import pickle
import os



st.set_page_config(
    page_title="Fraud Detection Dashboard",
    layout="wide"
)



st.markdown("""
<style>

.stApp {
    background-color: white;
}

/* Text Colors */
h1,h2,h3,h4,h5,h6,p,label,div {
    color: black !important;
}

/* Sidebar */
section[data-testid="stSidebar"] {
    background-color: #f5f5f5;
}

/* Cards */
.card {
    background: #f5f5f5;
    border-radius: 15px;
    padding: 20px;
    margin-bottom: 15px;
    border: 1px solid #ddd;
}

/* Buttons */
.stButton > button {
    background-color: #0066ff;
    color: white !important;
    border-radius: 10px;
    border: none;
    padding: 10px 20px;
    font-size: 16px;
    font-weight: bold;
}

.stButton > button:hover {
    background-color: #0052cc;
}

/* Inputs */
input, textarea {
    color: black !important;
}

/* Fraud Result */
.fraud-box {
    background-color: #ffe5e5;
    border: 2px solid red;
    padding: 20px;
    border-radius: 15px;
    text-align: center;
}

/* Safe Result */
.safe-box {
    background-color: #e6fff0;
    border: 2px solid green;
    padding: 20px;
    border-radius: 15px;
    text-align: center;
}

</style>
""", unsafe_allow_html=True)



@st.cache_resource
def load_model():
    with open("models/model.pkl", "rb") as f:
        model = pickle.load(f)
    return model

model = load_model()



st.title(" Financial Fraud Detection Dashboard")
st.write("Fraud transaction detection system")



st.sidebar.header("Transaction Inputs")

amount = st.sidebar.number_input(
    "Transaction Amount",
    min_value=0.0,
    max_value=100000.0,
    value=5000.0
)

hour = st.sidebar.slider(
    "Transaction Hour",
    0,
    23,
    12
)

num_transactions = st.sidebar.slider(
    "Number of Transactions",
    1,
    50,
    5
)

is_foreign = st.sidebar.selectbox(
    "Foreign Transaction?",
    ["No", "Yes"]
)

foreign_value = 1 if is_foreign == "Yes" else 0



col1, col2, col3, col4 = st.columns(4)

with col1:
    st.markdown(f"""
    <div class="card">
        <h3>Amount</h3>
        <h2>₹{amount:,.0f}</h2>
    </div>
    """, unsafe_allow_html=True)

with col2:
    st.markdown(f"""
    <div class="card">
        <h3>Hour</h3>
        <h2>{hour}:00</h2>
    </div>
    """, unsafe_allow_html=True)

with col3:
    st.markdown(f"""
    <div class="card">
        <h3>Transactions</h3>
        <h2>{num_transactions}</h2>
    </div>
    """, unsafe_allow_html=True)

with col4:
    st.markdown(f"""
    <div class="card">
        <h3>Foreign</h3>
        <h2>{is_foreign}</h2>
    </div>
    """, unsafe_allow_html=True)



prediction = None
probability = 0

if st.button(" Analyze Transaction"):

    input_data = pd.DataFrame([{
        "amount": amount,
        "hour": hour,
        "num_transactions": num_transactions,
        "is_foreign": foreign_value
    }])

    prediction = model.predict(input_data)[0]
    probability = model.predict_proba(input_data)[0][1]

    st.subheader("Fraud Analysis Result")

   

    if prediction == 1:

        st.markdown(f"""
        <div class="fraud-box">
            <h1>FRAUD DETECTED</h1>
            <h2>Risk Probability: {probability*100:.2f}%</h2>
        </div>
        """, unsafe_allow_html=True)

        st.write("Possible Reasons")

        reasons = []

        if amount > 20000:
            reasons.append("• Very high transaction amount")

        if hour < 6:
            reasons.append("• Transaction during unusual hours")

        if num_transactions > 10:
            reasons.append("• Too many transactions")

        if foreign_value == 1:
            reasons.append("• Foreign transaction detected")

        if len(reasons) == 0:
            reasons.append("• Suspicious activity detected by AI model")

        for r in reasons:
            st.write(r)

   
    else:

        st.markdown(f"""
        <div class="safe-box">
            <h1>LEGITIMATE TRANSACTION</h1>
            <h2>Fraud Probability: {probability*100:.2f}%</h2>
        </div>
        """, unsafe_allow_html=True)

        st.write("Transaction appears safe.")



st.subheader("Fraud Detection Insights")

if prediction is not None:

    if prediction == 1:
        fraud_count = 1
        safe_count = 0
    else:
        fraud_count = 0
        safe_count = 1

    chart_data = pd.DataFrame({
        "Category": ["Safe", "Fraud"],
        "Count": [safe_count, fraud_count]
    })

    st.bar_chart(chart_data.set_index("Category"))

else:

    chart_data = pd.DataFrame({
        "Category": ["Safe", "Fraud"],
        "Count": [85, 15]
    })

    st.bar_chart(chart_data.set_index("Category"))