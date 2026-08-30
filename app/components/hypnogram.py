import dash
from dash import dcc, html

CARD_BG = "#1A1D24"
ACCENT_BLUE = "#00D2FF"
BORDER_COLOR = "#2A2F3D"

def create_hypnogram_panel():
    return html.Div(style={'backgroundColor': CARD_BG, 'padding': '16px', 'borderRadius': '8px', 'border': f'1px solid {BORDER_COLOR}'}, children=[
        html.Div(style={'display': 'flex', 'justifyContent': 'space-between', 'alignItems': 'center', 'marginBottom': '10px'}, children=[
            html.H4("🌙 Sleep Staging & Hypnogram (CNN-BiLSTM-CRF Dual-Head)", style={'margin': 0, 'fontSize': '14px', 'color': ACCENT_BLUE}),
            html.Button('🔄 Run / Restore Model Staging', id='run-staging-btn', n_clicks=0, style={'padding': '6px 12px', 'backgroundColor': '#00897B', 'color': '#FFF', 'border': 'none', 'borderRadius': '4px', 'cursor': 'pointer', 'fontSize': '11px', 'fontWeight': 'bold'})
        ]),
        
        dcc.Loading(
            id='hypnogram-loading',
            type='circle',
            children=[
                dcc.Graph(
                    id='hypnogram-graph',
                    style={'height': '180px'},
                    config={'responsive': True}
                )
            ]
        )
    ])
