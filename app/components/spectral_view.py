import dash
from dash import dcc, html

CARD_BG = "#1A1D24"
ACCENT_BLUE = "#00D2FF"
BORDER_COLOR = "#2A2F3D"

def create_spectral_panel():
    return html.Div(style={'backgroundColor': CARD_BG, 'padding': '16px', 'borderRadius': '8px', 'border': f'1px solid {BORDER_COLOR}'}, children=[
        html.H4("📊 Spectral Analysis & Band Powers", style={'marginTop': 0, 'marginBottom': '12px', 'fontSize': '14px', 'color': ACCENT_BLUE}),
        
        dcc.Tabs(id='spectral-tabs', value='tab-psd', children=[
            dcc.Tab(label='📈 Welch PSD Spectrum', value='tab-psd', style={'backgroundColor': '#141822', 'color': '#A0AEC0'}, selected_style={'backgroundColor': CARD_BG, 'color': ACCENT_BLUE, 'fontWeight': 'bold'}),
            dcc.Tab(label='🔥 Spectrogram Heatmap', value='tab-spectrogram', style={'backgroundColor': '#141822', 'color': '#A0AEC0'}, selected_style={'backgroundColor': CARD_BG, 'color': ACCENT_BLUE, 'fontWeight': 'bold'}),
            dcc.Tab(label='🌊 Band Powers over Time (δ/θ/α/β/γ)', value='tab-bands', style={'backgroundColor': '#141822', 'color': '#A0AEC0'}, selected_style={'backgroundColor': CARD_BG, 'color': ACCENT_BLUE, 'fontWeight': 'bold'})
        ]),

        dcc.Loading(
            id='spectral-loading',
            type='circle',
            children=[
                dcc.Graph(id='spectral-graph', style={'height': '380px', 'marginTop': '15px'})
            ]
        )
    ])
