import os
import json
import dash
from dash import dcc, html

CARD_BG = "#1A1D24"
ACCENT_BLUE = "#00D2FF"
BORDER_COLOR = "#2A2F3D"

CONFIG_DIR = os.path.join(os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__)))), "configs")
MONTAGE_FILE = os.path.join(CONFIG_DIR, "custom_montages.json")

def load_saved_montages():
    if os.path.exists(MONTAGE_FILE):
        try:
            with open(MONTAGE_FILE, 'r') as f:
                return json.load(f)
        except Exception:
            pass
    return {
        "Standard Bipolar": "F3-C3, C3-O1, F4-C4, C4-O2",
        "Frontal Bipolar": "F3-Fz, Fz-F4, C3-Cz, Cz-C4"
    }

def save_custom_montage(name, pair_str):
    montages = load_saved_montages()
    montages[name] = pair_str
    os.makedirs(CONFIG_DIR, exist_ok=True)
    with open(MONTAGE_FILE, 'w') as f:
        json.dump(montages, f, indent=2)

def create_montage_panel():
    saved_montages = load_saved_montages()
    
    return html.Div(style={'backgroundColor': CARD_BG, 'padding': '16px', 'borderRadius': '8px', 'border': f'1px solid {BORDER_COLOR}'}, children=[
        html.H4("🧠 EEG Montages & Reference", style={'marginTop': 0, 'marginBottom': '10px', 'fontSize': '14px', 'color': ACCENT_BLUE}),
        
        html.Label("Montage Selection:", style={'fontSize': '12px', 'color': '#A0AEC0'}),
        dcc.Dropdown(
            id='montage-dropdown',
            options=[
                {'label': 'Raw Channel Referencing', 'value': 'raw'},
                {'label': 'Average EEG Reference (CAR)', 'value': 'average'},
                {'label': 'Standard Longitudinal Bipolar', 'value': 'bipolar'}
            ] + [{'label': f"Custom: {k}", 'value': f"custom_{k}"} for k in saved_montages.keys()],
            value='raw',
            clearable=False,
            style={'color': '#000', 'marginTop': '4px', 'marginBottom': '10px'}
        ),

        html.Div(id='custom-montage-box', style={'marginTop': '10px'}, children=[
            html.Label("Custom Pairings (e.g. F3-C3, C3-O1):", style={'fontSize': '11px', 'color': '#A0AEC0'}),
            dcc.Input(
                id='custom-montage-input',
                type='text',
                placeholder='F3-C3, C3-O1, F4-C4, C4-O2',
                style={'width': '100%', 'padding': '6px', 'backgroundColor': '#12141C', 'color': '#FFF', 'border': f'1px solid {BORDER_COLOR}', 'borderRadius': '4px', 'marginTop': '4px'}
            ),
            html.Div(style={'display': 'flex', 'gap': '8px', 'marginTop': '8px'}, children=[
                dcc.Input(id='montage-name-input', type='text', placeholder='Montage Name', style={'flex': 1, 'padding': '6px', 'backgroundColor': '#12141C', 'color': '#FFF', 'border': f'1px solid {BORDER_COLOR}', 'borderRadius': '4px'}),
                html.Button('Save Montage', id='save-montage-btn', n_clicks=0, style={'padding': '6px 12px', 'backgroundColor': '#2A2F3D', 'color': '#FFF', 'border': 'none', 'borderRadius': '4px', 'cursor': 'pointer', 'fontSize': '11px'})
            ])
        ])
    ])
