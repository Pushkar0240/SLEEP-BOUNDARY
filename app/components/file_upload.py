import dash
from dash import dcc, html
from configs.config import PathConfig

path_cfg = PathConfig()
DARK_BG = "#121214"
CARD_BG = "#1A1D24"
ACCENT_BLUE = "#00D2FF"
BORDER_COLOR = "#2A2F3D"
TEXT_COLOR = "#E0E6ED"

def create_file_upload_header(available_subjects):
    return html.Div(children=[
        # Header Title Bar
        html.Div(style={
            'display': 'flex',
            'justifyContent': 'space-between',
            'alignItems': 'center',
            'borderBottom': f'1px solid {BORDER_COLOR}',
            'paddingBottom': '15px',
            'marginBottom': '20px'
        }, children=[
            html.Div([
                html.H1("SLEEPMLTT Research EEG Analyzer", style={'margin': 0, 'fontSize': '24px', 'fontWeight': '700', 'color': '#FFFFFF'}),
                html.P("Polysomnography (PSG) Signal, Hypnogram & Dual Boundary System", style={'margin': '4px 0 0 0', 'fontSize': '13px', 'color': '#8A99AD'})
            ]),
            html.Div(id='header-status-badge', style={
                'backgroundColor': '#212636',
                'border': f'1px solid {BORDER_COLOR}',
                'borderRadius': '6px',
                'padding': '8px 16px',
                'fontSize': '12px',
                'fontWeight': '600'
            }, children="Ready")
        ]),

        # Upload & Subject Control Box
        html.Div(style={
            'display': 'grid',
            'gridTemplateColumns': '1fr 2fr',
            'gap': '15px',
            'marginBottom': '20px'
        }, children=[

            # Subject Dropdown Card
            html.Div(style={'backgroundColor': CARD_BG, 'padding': '16px', 'borderRadius': '8px', 'border': f'1px solid {BORDER_COLOR}'}, children=[
                html.H4("📁 Select Recording", style={'marginTop': 0, 'marginBottom': '10px', 'fontSize': '14px', 'color': ACCENT_BLUE}),
                html.Label("Existing Dataset Subject:", style={'fontSize': '12px', 'color': '#A0AEC0'}),
                dcc.Dropdown(
                    id='subject-dropdown',
                    options=[{'label': s, 'value': s} for s in available_subjects],
                    value=available_subjects[0] if available_subjects else None,
                    clearable=False,
                    style={'color': '#000', 'marginTop': '4px'}
                )
            ]),

            # Upload Box Card
            html.Div(style={'backgroundColor': CARD_BG, 'padding': '16px', 'borderRadius': '8px', 'border': f'1px solid {BORDER_COLOR}'}, children=[
                html.H4("📤 Upload New EDF File", style={'marginTop': 0, 'marginBottom': '10px', 'fontSize': '14px', 'color': ACCENT_BLUE}),
                dcc.Upload(
                    id='upload-edf-data',
                    children=html.Div([
                        'Drag and Drop or ',
                        html.A('Select .edf File', style={'color': ACCENT_BLUE, 'fontWeight': 'bold', 'textDecoration': 'underline'})
                    ]),
                    style={
                        'width': '100%',
                        'height': '45px',
                        'lineHeight': '45px',
                        'borderWidth': '1px',
                        'borderStyle': 'dashed',
                        'borderRadius': '6px',
                        'borderColor': BORDER_COLOR,
                        'textAlign': 'center',
                        'backgroundColor': '#141822',
                        'cursor': 'pointer',
                        'fontSize': '13px'
                    },
                    multiple=False
                )
            ])
        ])
    ])
