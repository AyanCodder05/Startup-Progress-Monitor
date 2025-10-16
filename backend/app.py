from flask import Flask, jsonify, request
import pandas as pd
from model import load_or_train_model
import numpy as np

app = Flask(__name__)

# Load model and data once at startup
model, full_df = load_or_train_model()

@app.route('/api/states', methods=['GET'])
def get_states():
    states = full_df['state'].dropna().unique().tolist()
    return jsonify(sorted(states))

@app.route('/api/cities/<state>', methods=['GET'])
def get_cities(state):
    cities = full_df[full_df['state'] == state]['city'].dropna().unique().tolist()
    return jsonify(sorted(cities))

@app.route('/api/startup_data', methods=['GET'])
def get_startup_data():
    state = request.args.get('state')
    city = request.args.get('city')
    df = full_df.copy()
    if state:
        df = df[df['state'] == state]
    if city:
        df = df[df['city'] == city]
    return jsonify(df.to_dict(orient='records'))

@app.route('/api/stats', methods=['GET'])
def get_stats():
    state = request.args.get('state')
    city = request.args.get('city')
    df = full_df.copy()
    if state:
        df = df[df['state'] == state]
    if city:
        df = df[df['city'] == city]

    if df.empty:
        return jsonify({})

    total_startups = len(df)
    total_employees = int(df['employees'].sum())
    profit_count = int((df['profit_loss'] == 'profit').sum())
    loss_count = int((df['profit_loss'] == 'loss').sum())
    avg_investment = float(df['investment_crore'].mean())
    profit_percentage = round((profit_count / total_startups) * 100, 2) if total_startups > 0 else 0

    return jsonify({
        'total_startups': total_startups,
        'total_employees': total_employees,
        'profit_count': profit_count,
        'loss_count': loss_count,
        'avg_investment': round(avg_investment, 2),
        'profit_percentage': profit_percentage
    })

@app.route('/api/predict', methods=['GET'])
def predict():
    state = request.args.get('state')
    city = request.args.get('city')
    df = full_df.copy()
    if state:
        df = df[df['state'] == state]
    if city:
        df = df[df['city'] == city]

    # ✅ FIX: Filter to only 'profit' startups to base the area's growth projection on successful companies.
    profitable_df = df[df['profit_loss'] == 'profit']
    
    # Use the filtered dataframe for statistics, or the original if the profitable one is empty.
    if profitable_df.empty:
        if df.empty:
             return jsonify({'growth_probability': 0.0, 'growth_score': 0})
        df_for_stats = df
    else:
        df_for_stats = profitable_df

    latest_year = df_for_stats['year'].max()
    avg_employees = df_for_stats['employees'].mean()
    avg_investment = df_for_stats['investment_crore'].mean()

    X_future = np.array([[avg_employees, avg_investment, latest_year + 1]])
    prob = model.predict_proba(X_future)[0][1]

    # ✅ FIX: Cap the max score at 95 to reflect the inherent uncertainty of area-level prediction.
    growth_score = min(95, max(0, int(prob * 100)))

    return jsonify({
        'growth_probability': round(float(prob), 4),
        'growth_score': growth_score
    })

# ✅ NEW: Company-level prediction endpoint
@app.route('/api/predict_company', methods=['GET'])
def predict_company():
    startup_name = request.args.get('startup_name')
    if not startup_name:
        return jsonify({'error': 'startup_name is required'}), 400

    company_row = full_df[full_df['startup_name'] == startup_name]
    if company_row.empty:
        return jsonify({'error': 'Startup not found'}), 404

    row = company_row.iloc[0]
    current_status = row['profit_loss']
    employees = row['employees']
    investment = row['investment_crore']
    current_year = row['year']
    
    next_year = current_year + 1
    X_future = np.array([[employees, investment, next_year]])
    prob_profit = model.predict_proba(X_future)[0][1]
    
    # Investment Safety Score
    if current_status == 'profit':
        # Higher base for profitable companies
        safety_score = min(100, 70 + prob_profit * 30)
    else:
        # Lower base for loss-making companies
        safety_score = prob_profit * 60
    
    safety_score = int(round(safety_score))
    
    if safety_score >= 80:
        recommendation = "✅ Strong Buy – High safety"
    elif safety_score >= 60:
        recommendation = "🟡 Moderate Buy – Monitor closely"
    elif safety_score >= 40:
        recommendation = "⚠️ Hold – High risk"
    else:
        recommendation = "❌ Avoid – Very high risk"

    return jsonify({
        'startup_name': startup_name,
        'current_status': current_status,
        'city': row['city'],
        'state': row['state'],
        'employees': int(employees),
        'investment_crore': float(investment),
        'current_year': int(current_year),
        'future_profit_probability': round(float(prob_profit), 4),
        'investment_safety_score': safety_score,
        'recommendation': recommendation
    })

if __name__ == '__main__':
    app.run(debug=True, port=5000)