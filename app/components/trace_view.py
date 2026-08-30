import dash
from dash import dcc, html

CARD_BG = "#1A1D24"
ACCENT_BLUE = "#00D2FF"
BORDER_COLOR = "#2A2F3D"

def create_trace_controls():
    return html.Div(style={
        'display': 'grid',
        'gridTemplateColumns': 'repeat(auto-fit, minmax(260px, 1fr))',
        'gap': '15px',
        'marginBottom': '20px'
    }, children=[

        # View Mode & Epoch Paging
        html.Div(style={'backgroundColor': CARD_BG, 'padding': '16px', 'borderRadius': '8px', 'border': f'1px solid {BORDER_COLOR}'}, children=[
            html.H4("⚙️ View Mode & Epochs", style={'marginTop': 0, 'marginBottom': '10px', 'fontSize': '14px', 'color': ACCENT_BLUE}),
            
            html.Label("Range Mode:", style={'fontSize': '12px', 'color': '#A0AEC0'}),
            dcc.RadioItems(
                id='view-mode',
                options=[
                    {'label': ' Full Recording', 'value': 'full'},
                    {'label': ' Sleep Onset Window', 'value': 'so_win'},
                    {'label': ' Awakening Window', 'value': 'aw_win'}
                ],
                value='full',
                labelStyle={'display': 'block', 'margin': '4px 0', 'fontSize': '12px', 'cursor': 'pointer'}
            ),
            
            html.Label("Epoch Length:", style={'fontSize': '12px', 'color': '#A0AEC0', 'marginTop': '8px', 'display': 'block'}),
            dcc.Dropdown(
                id='epoch-size-dropdown',
                options=[
                    {'label': '10 Seconds', 'value': 10},
                    {'label': '30 Seconds (PSG Standard)', 'value': 30},
                    {'label': '60 Seconds (1 Min)', 'value': 60},
                    {'label': '300 Seconds (5 Min)', 'value': 300},
                    {'label': 'Full Selected Range', 'value': 0}
                ],
                value=300,
                clearable=False,
                style={'color': '#000', 'marginTop': '4px'}
            )
        ]),

        # Navigation & Boundary Focal Jump
        html.Div(style={'backgroundColor': CARD_BG, 'padding': '16px', 'borderRadius': '8px', 'border': f'1px solid {BORDER_COLOR}'}, children=[
            html.H4("🧭 Navigation & Jump", style={'marginTop': 0, 'marginBottom': '10px', 'fontSize': '14px', 'color': ACCENT_BLUE}),
            
            html.Div(style={'display': 'flex', 'gap': '8px', 'marginBottom': '12px'}, children=[
                html.Button('<< Prev Page', id='prev-btn', n_clicks=0, style={'flex': 1, 'padding': '8px', 'backgroundColor': '#2A2F3D', 'color': '#FFF', 'border': 'none', 'borderRadius': '4px', 'cursor': 'pointer'}),
                html.Button('Next Page >>', id='next-btn', n_clicks=0, style={'flex': 1, 'padding': '8px', 'backgroundColor': '#2A2F3D', 'color': '#FFF', 'border': 'none', 'borderRadius': '4px', 'cursor': 'pointer'}),
            ]),

            html.Div(style={'display': 'flex', 'gap': '8px'}, children=[
                html.Button('🎯 Jump to Sleep Onset', id='jump-so-btn', n_clicks=0, style={'flex': 1, 'padding': '8px', 'backgroundColor': '#0D47A1', 'color': '#FFF', 'border': 'none', 'borderRadius': '4px', 'cursor': 'pointer', 'fontSize': '11px'}),
                html.Button('🎯 Jump to Awakening', id='jump-aw-btn', n_clicks=0, style={'flex': 1, 'padding': '8px', 'backgroundColor': '#1B5E20', 'color': '#FFF', 'border': 'none', 'borderRadius': '4px', 'cursor': 'pointer', 'fontSize': '11px'}),
            ])
        ]),

        # Amplitude Gain Slider
        html.Div(style={'backgroundColor': CARD_BG, 'padding': '16px', 'borderRadius': '8px', 'border': f'1px solid {BORDER_COLOR}'}, children=[
            html.H4("🎚️ Gain & Scale", style={'marginTop': 0, 'marginBottom': '10px', 'fontSize': '14px', 'color': ACCENT_BLUE}),
            
            html.Div(style={'display': 'flex', 'justifyContent': 'space-between', 'alignItems': 'center'}, children=[
                html.Label("Channel Gain (µV Offset):", style={'fontSize': '12px', 'color': '#A0AEC0'}),
                html.Span(id='gain-val-label', children="200 µV", style={'fontSize': '12px', 'color': ACCENT_BLUE, 'fontWeight': 'bold'})
            ]),
            dcc.Slider(
                id='gain-slider',
                min=50, max=1000, step=25, value=200,
                marks={50: '50', 200: '200', 500: '500', 1000: '1k'},
                tooltip={"placement": "bottom", "always_visible": False}
            )
        ])
    ])
