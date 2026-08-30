import dash
from dash import dcc, html

CARD_BG = "#1A1D24"
ACCENT_BLUE = "#00D2FF"
BORDER_COLOR = "#2A2F3D"

def create_export_panel():
    return html.Div(style={'backgroundColor': CARD_BG, 'padding': '16px', 'borderRadius': '8px', 'border': f'1px solid {BORDER_COLOR}'}, children=[
        html.H4("💾 Exporters & Data Saving", style={'marginTop': 0, 'marginBottom': '12px', 'fontSize': '14px', 'color': ACCENT_BLUE}),
        
        html.Div(style={'display': 'flex', 'gap': '12px', 'flexWrap': 'wrap'}, children=[
            html.Button('📦 Export Recording to EDF (MNE)', id='export-edf-btn', n_clicks=0, style={'padding': '8px 14px', 'backgroundColor': '#00897B', 'color': '#FFF', 'border': 'none', 'borderRadius': '4px', 'cursor': 'pointer', 'fontSize': '12px', 'fontWeight': 'bold'}),
            html.Button('📊 Export Predictions CSV', id='export-predictions-btn', n_clicks=0, style={'padding': '8px 14px', 'backgroundColor': '#1976D2', 'color': '#FFF', 'border': 'none', 'borderRadius': '4px', 'cursor': 'pointer', 'fontSize': '12px', 'fontWeight': 'bold'}),
            dcc.Download(id='download-edf-file'),
            dcc.Download(id='download-predictions-file')
        ])
    ])
