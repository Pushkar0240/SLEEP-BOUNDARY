import dash
from dash import dcc, html

CARD_BG = "#1A1D24"
ACCENT_BLUE = "#00D2FF"
BORDER_COLOR = "#2A2F3D"

def create_filter_panel():
    return html.Div(style={'backgroundColor': CARD_BG, 'padding': '16px', 'borderRadius': '8px', 'border': f'1px solid {BORDER_COLOR}'}, children=[
        html.H4("⚡ Real-time Filtering", style={'marginTop': 0, 'marginBottom': '10px', 'fontSize': '14px', 'color': ACCENT_BLUE}),
        
        html.Div(style={'display': 'grid', 'gridTemplateColumns': '1fr 1fr 1fr', 'gap': '10px'}, children=[
            html.Div([
                html.Label("High-pass Cutoff:", style={'fontSize': '11px', 'color': '#A0AEC0'}),
                dcc.Dropdown(
                    id='hp-filter',
                    options=[{'label': '0.1 Hz', 'value': 0.1}, {'label': '0.3 Hz', 'value': 0.3}, {'label': '0.5 Hz', 'value': 0.5}, {'label': 'Off', 'value': 0}],
                    value=0.3, clearable=False, style={'color': '#000'}
                )
            ]),
            html.Div([
                html.Label("Low-pass Cutoff:", style={'fontSize': '11px', 'color': '#A0AEC0'}),
                dcc.Dropdown(
                    id='lp-filter',
                    options=[{'label': '15 Hz', 'value': 15}, {'label': '30 Hz', 'value': 30}, {'label': '35 Hz', 'value': 35}, {'label': '70 Hz', 'value': 70}, {'label': 'Off', 'value': 0}],
                    value=35, clearable=False, style={'color': '#000'}
                )
            ]),
            html.Div([
                html.Label("Notch Filter:", style={'fontSize': '11px', 'color': '#A0AEC0'}),
                dcc.Dropdown(
                    id='notch-filter',
                    options=[{'label': '50 Hz', 'value': 50}, {'label': '60 Hz', 'value': 60}, {'label': 'Off', 'value': 0}],
                    value=60, clearable=False, style={'color': '#000'}
                )
            ])
        ])
    ])
