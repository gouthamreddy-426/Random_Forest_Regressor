import streamlit as st
import pickle
import numpy as np

# --------------------------------
# PAGE CONFIG
# --------------------------------

st.set_page_config(
    page_title="Startup Valuation Forecast",
    page_icon="🚀",
    layout="centered"
)

# --------------------------------
# LOAD MODEL
# --------------------------------

model = pickle.load(
    open(
        "models/random_forest_regressor.pkl",
        "rb"
    )
)

scaler = pickle.load(
    open(
        "models/scaler.pkl",
        "rb"
    )
)

# --------------------------------
# CUSTOM CSS
# --------------------------------

st.markdown(
    """
    <style>

    .stApp{
        background: linear-gradient(
            135deg,
            #0f172a,
            #1e293b,
            #334155
        );
        color:white;
    }

    .title{
        text-align:center;
        font-size:42px;
        font-weight:bold;
        color:#38bdf8;
        margin-bottom:20px;
    }

    .subtitle{
        text-align:center;
        font-size:18px;
        color:#cbd5e1;
        margin-bottom:30px;
    }

    .card{
        background: rgba(255,255,255,0.08);
        padding:25px;
        border-radius:16px;
        backdrop-filter: blur(10px);
        margin-top:20px;
    }

    .stButton>button{
        width:100%;
        height:3em;
        border:none;
        border-radius:12px;
        background: linear-gradient(
            135deg,
            #06b6d4,
            #3b82f6
        );
        color:white;
        font-size:18px;
        font-weight:bold;
    }

    .stButton>button:hover{
        background: linear-gradient(
            135deg,
            #f97316,
            #ec4899
        );
        color:white;
    }

    .prediction{
        background: linear-gradient(
            135deg,
            #10b981,
            #22c55e
        );
        padding:20px;
        border-radius:14px;
        text-align:center;
        font-size:28px;
        font-weight:bold;
        margin-top:20px;
        color:white;
    }

    </style>
    """,
    unsafe_allow_html=True
)

# --------------------------------
# TITLE
# --------------------------------

st.markdown(
    '<div class="title">Startup Valuation Forecast</div>',
    unsafe_allow_html=True
)

st.markdown(
    '<div class="subtitle">Predict startup valuation using Random Forest Regression</div>',
    unsafe_allow_html=True
)

st.markdown(
    '<div class="card">',
    unsafe_allow_html=True
)

# --------------------------------
# INPUTS
# --------------------------------

funding_amount = st.slider(
    "Funding Amount ($)",
    50000,
    5000000,
    500000
)

team_size = st.slider(
    "Team Size",
    2,
    100,
    15
)

monthly_users = st.slider(
    "Monthly Active Users",
    500,
    100000,
    5000
)

revenue = st.slider(
    "Monthly Revenue ($)",
    10000,
    5000000,
    100000
)

years_market = st.slider(
    "Years in Market",
    1,
    15,
    3
)

# --------------------------------
# PREDICTION
# --------------------------------

if st.button("Forecast Valuation"):

    features = np.array([
        [
            funding_amount,
            team_size,
            monthly_users,
            revenue,
            years_market
        ]
    ])

    scaled_features = scaler.transform(
        features
    )

    prediction = model.predict(
        scaled_features
    )

    st.markdown(
        f'''
        <div class="prediction">
        Estimated Startup Valuation:<br>
        $ {prediction[0]:,.2f}
        </div>
        ''',
        unsafe_allow_html=True
    )

st.markdown(
    '</div>',
    unsafe_allow_html=True
)