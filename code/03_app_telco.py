"""
Telco Customer Churn Dashboard
Run: python app_telco.py
Open: http://localhost:8050
"""

import pandas as pd
import numpy as np
import joblib
import plotly.express as px
import plotly.graph_objects as go
from dash import Dash, dcc, html, Input, Output
import dash_bootstrap_components as dbc

print("Loading Telco dataset...")
df = pd.read_csv('telco_customer_data.csv')

# Churn ko 0/1 me badlo - ye line missing thi
df['is_churned'] = (df['Churn'] == 'Yes').astype(int)

try:
    model = joblib.load('telco_churn_model.pkl')
    print("Model loaded!")
except:
    print("Model not found. Run churn_model_telco.ipynb first.")

df['TotalCharges'] = pd.to_numeric(df['TotalCharges'], errors='coerce').fillna(0)

app = Dash(__name__, external_stylesheets=[dbc.themes.BOOTSTRAP])
server = app.server

app.layout = dbc.Container([
    dbc.Row([
        dbc.Col(html.H1("Telco Customer Churn Dashboard", className="text-center my-4"), width=12)
    ]),
    
    dbc.Row([
        dbc.Col([
            html.H5("Filters", className="text-primary"),
            html.Hr(),
            dcc.Dropdown(id='contract-filter', options=[
                {'label': 'All Contracts', 'value': 'all'},
                {'label': 'Month-to-month', 'value': 'Month-to-month'},
                {'label': 'One year', 'value': 'One year'},
                {'label': 'Two year', 'value': 'Two year'}
            ], value='all', className="mb-3"),
            
            dcc.Dropdown(id='internet-filter', options=[
                {'label': 'All Internet Types', 'value': 'all'},
                {'label': 'DSL', 'value': 'DSL'},
                {'label': 'Fiber optic', 'value': 'Fiber optic'},
                {'label': 'No internet', 'value': 'No'}
            ], value='all', className="mb-3"),
            
            html.P("Max Tenure (months):"),
            dcc.Slider(id='tenure-slider', min=0, max=72, step=1, value=72,
                      marks={0: '0mo', 24: '24mo', 48: '48mo', 72: '72mo'},
                      tooltip={"placement": "bottom", "always_visible": True}),
        ], width=3, className="bg-light p-4 rounded"),
        
        dbc.Col([
            dcc.Graph(id='churn-rate-gauge'),
        ], width=9),
    ]),
    
    dbc.Row([
        dbc.Col([
            html.H5("Churn Rate by Contract", className="text-primary"),
            dcc.Graph(id='churn-by-contract'),
        ], width=4),
        
        dbc.Col([
            html.H5("Churn Rate by Internet Type", className="text-primary"),
            dcc.Graph(id='churn-by-internet'),
        ], width=4),
        
        dbc.Col([
            html.H5("Customer Distribution", className="text-primary"),
            dcc.Graph(id='customer-distribution'),
        ], width=4),
    ], className="my-4"),
], fluid=True)

@app.callback(
    [Output('churn-rate-gauge', 'figure'),
     Output('churn-by-contract', 'figure'),
     Output('churn-by-internet', 'figure'),
     Output('customer-distribution', 'figure')],
    [Input('contract-filter', 'value'),
     Input('internet-filter', 'value'),
     Input('tenure-slider', 'value')]
)
def update_dashboard(contract, internet, tenure):
    filtered_df = df.copy()
    
    if contract != 'all':
        filtered_df = filtered_df[filtered_df['Contract'] == contract]
    
    if internet != 'all':
        filtered_df = filtered_df[filtered_df['InternetService'] == internet]
    
    filtered_df = filtered_df[filtered_df['tenure'] <= tenure]

    if len(filtered_df) == 0:
        filtered_df = df.copy()
    
    churn_rate = filtered_df['is_churned'].mean() * 100
    gauge_fig = go.Figure(go.Indicator(
        mode="gauge+number",
        value=churn_rate,
        title={'text': "Overall Churn Rate (%)"},
        gauge={'axis': {'range': [0, 50]},
               'bar': {'color': "red"},
               'steps': [{'range': [0, 15], 'color': "green"},
                        {'range': [15, 30], 'color': "yellow"},
                        {'range': [30, 50], 'color': "red"}]},
    ))
    
    contract_fig = px.bar(
        filtered_df.groupby('Contract')['is_churned'].mean().reset_index(),
        x='Contract', y='is_churned', color='is_churned',
        color_continuous_scale='RdYlGn_r',
        title='Churn Rate by Contract Type'
    )
    contract_fig.update_layout(yaxis_title="Churn Rate")
    
    internet_fig = px.bar(
        filtered_df.groupby('InternetService')['is_churned'].mean().reset_index(),
        x='InternetService', y='is_churned', color='is_churned',
        color_continuous_scale='RdYlGn_r',
        title='Churn Rate by Internet Service'
    )
    internet_fig.update_layout(yaxis_title="Churn Rate")
    
    tenure_fig = px.histogram(
        filtered_df, x='tenure', color='is_churned',
        barmode='overlay', opacity=0.7,
        title='Customer Tenure Distribution'
    )
    
    return gauge_fig, contract_fig, internet_fig, tenure_fig

if __name__ == '__main__':
    print("Starting Telco Churn Dashboard...")
    print("Open http://localhost:8050 in your browser")
    app.run(debug=True, host='0.0.0.0', port=8050)