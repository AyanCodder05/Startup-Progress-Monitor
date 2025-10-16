import streamlit as st
import requests
import pandas as pd
import plotly.express as px
import plotly.graph_objects as go

API_BASE = "http://localhost:5000/api"

st.set_page_config(page_title="Startup Progress Monitor", layout="wide")
st.title("🚀 Startup Progress Monitor - India")

# Fetch states
try:
    states_res = requests.get(f"{API_BASE}/states")
    states = states_res.json() if states_res.status_code == 200 else []
except:
    st.error("⚠️ Backend not running. Start Flask server first!")
    st.stop()

# State selection
selected_state = st.selectbox("Select State", [""] + sorted(states))

# City selection (dynamic)
cities = []
if selected_state:
    try:
        cities_res = requests.get(f"{API_BASE}/cities/{selected_state}")
        cities = cities_res.json() if cities_res.status_code == 200 else []
    except:
        st.warning("Could not load cities.")

selected_city = st.selectbox("Select City", [""] + sorted(cities))

# Fetch data only if selection made
if selected_state or selected_city:
    params = {}
    if selected_state:
        params['state'] = selected_state
    if selected_city:
        params['city'] = selected_city

    # Fetch stats
    try:
        stats_res = requests.get(f"{API_BASE}/stats", params=params)
        stats = stats_res.json() if stats_res.status_code == 200 else {}
    except Exception as e:
        st.error(f"Error loading stats: {e}")
        stats = {}

    if stats:
        col1, col2, col3, col4 = st.columns(4)
        col1.metric("Total Startups", stats.get('total_startups', 0))
        col2.metric("Total Employees", f"{stats.get('total_employees', 0):,}")
        col3.metric("Avg Investment (₹Cr)", stats.get('avg_investment', 0))
        col4.metric("Profitability %", f"{stats.get('profit_percentage', 0)}%")

        # Profit vs Loss Pie
        fig_pie = px.pie(
            names=['Profit', 'Loss'],
            values=[stats['profit_count'], stats['loss_count']],
            title="Profit vs Loss Distribution",
            color_discrete_sequence=['#2E8B57', '#DC143C']
        )
        st.plotly_chart(fig_pie, use_container_width=True)

        # Fetch raw data for trend chart
        try:
            data_res = requests.get(f"{API_BASE}/startup_data", params=params)
            data = data_res.json() if data_res.status_code == 200 else []
            df = pd.DataFrame(data)
        except:
            df = pd.DataFrame()

        if not df.empty:
            # Investment trend over years
            trend = df.groupby('year')['investment_crore'].sum().reset_index()
            fig_line = px.line(
                trend,
                x='year',
                y='investment_crore',
                title="Investment Trend (₹ Crore)",
                markers=True
            )
            st.plotly_chart(fig_line, use_container_width=True)

        # Prediction
        st.divider()
        if st.button("🔮 Predict Future Growth"):
            try:
                pred_res = requests.get(f"{API_BASE}/predict", params=params)
                pred = pred_res.json() if pred_res.status_code == 200 else {}
                if pred:
                    score = pred.get('growth_score', 0)
                    prob = pred.get('growth_probability', 0)

                    st.subheader(f"📈 Predicted Growth Score: **{score}/100**")
                    st.progress(score / 100)

                    fig_gauge = go.Figure(go.Indicator(
                        mode="gauge+number",
                        value=score,
                        title={'text': "Growth Potential"},
                        gauge={
                            'axis': {'range': [0, 100]},
                            'bar': {'color': "#1f77b4"},
                            'steps': [
                                {'range': [0, 30], 'color': "#ff9999"},
                                {'range': [30, 70], 'color': "#ffcc66"},
                                {'range': [70, 100], 'color': "#99cc99"}
                            ]
                        }
                    ))
                    st.plotly_chart(fig_gauge, use_container_width=True)

                    st.info(f"Probability of future profitability: **{prob:.2%}**")
                else:
                    st.warning("No prediction available for this region.")
            except Exception as e:
                st.error(f"Prediction failed: {e}")
    else:
        st.info("No startup data available for the selected filters.")
else:
    st.info("👈 Select a state and city to begin analysis.")
# Add this AFTER the existing prediction button section in streamlit_app.py

st.divider()
st.subheader("🔍 Analyze a Specific Startup")

# Get all startup names for dropdown
try:
    data_res = requests.get(f"{API_BASE}/startup_data")
    all_data = data_res.json() if data_res.status_code == 200 else []
    startup_names = sorted(list(set([item['startup_name'] for item in all_data])))
except:
    startup_names = []

selected_startup = st.selectbox("Select a Startup", [""] + startup_names)

if selected_startup:
    try:
        pred_res = requests.get(f"{API_BASE}/predict_company", params={"startup_name": selected_startup})
        if pred_res.status_code == 200:
            comp = pred_res.json()
            
            # Display company info
            st.markdown(f"### 🏢 {comp['startup_name']}")
            col1, col2, col3 = st.columns(3)
            col1.metric("📍 Location", f"{comp['city']}, {comp['state']}")
            col2.metric("👥 Employees", comp['employees'])
            col3.metric("💰 Investment (₹Cr)", comp['investment_crore'])
            
            # Current status
            status_color = "green" if comp['current_status'] == 'profit' else "red"
            st.markdown(f"**Current Status (Year {comp['current_year']}):** <span style='color:{status_color}'>{comp['current_status'].upper()}</span>", unsafe_allow_html=True)
            
            # Prediction
            st.subheader("🔮 Future Outlook")
            st.write(f"**Profit Probability (Year {comp['current_year'] + 1}):** {comp['future_profit_probability']:.2%}")
            
            # Safety Score
            st.subheader("🛡️ Investment Safety")
            st.progress(comp['investment_safety_score'] / 100)
            st.markdown(f"**Score: {comp['investment_safety_score']}/100**")
            st.markdown(f"**Recommendation:** {comp['recommendation']}")
            
        else:
            st.error("Startup not found.")
    except Exception as e:
        st.error(f"Error: {e}")