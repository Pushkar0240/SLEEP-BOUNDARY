import dash
from dash import dcc, html, dash_table

CARD_BG = "#1A1D24"
ACCENT_BLUE = "#00D2FF"
BORDER_COLOR = "#2A2F3D"

def create_annotation_panel():
    return html.Div(style={'backgroundColor': CARD_BG, 'padding': '16px', 'borderRadius': '8px', 'border': f'1px solid {BORDER_COLOR}'}, children=[
        html.H4("📝 Interactive MNE Annotations", style={'marginTop': 0, 'marginBottom': '10px', 'fontSize': '14px', 'color': ACCENT_BLUE}),
        
        # Event Marking Inputs
        html.Div(style={'display': 'grid', 'gridTemplateColumns': '1fr 1fr 1fr 1fr', 'gap': '10px', 'marginBottom': '12px'}, children=[
            html.Div([
                html.Label("Event Type:", style={'fontSize': '11px', 'color': '#A0AEC0'}),
                dcc.Dropdown(
                    id='annot-type-dropdown',
                    options=[
                        {'label': '⚡ Seizure', 'value': 'seizure'},
                        {'label': '📍 Spike / Sharp', 'value': 'spike'},
                        {'label': '🚫 Artefact', 'value': 'artefact'},
                        {'label': '🌊 K-Complex / Spindle', 'value': 'k_complex'},
                        {'label': '✏️ Custom Event', 'value': 'custom'}
                    ],
                    value='seizure', clearable=False, style={'color': '#000'}
                )
            ]),
            html.Div([
                html.Label("Onset Timestamp (s):", style={'fontSize': '11px', 'color': '#A0AEC0'}),
                dcc.Input(id='annot-onset-input', type='number', placeholder='Onset (s)', style={'width': '100%', 'padding': '6px', 'backgroundColor': '#12141C', 'color': '#FFF', 'border': f'1px solid {BORDER_COLOR}', 'borderRadius': '4px', 'marginTop': '4px'})
            ]),
            html.Div([
                html.Label("Duration (s):", style={'fontSize': '11px', 'color': '#A0AEC0'}),
                dcc.Input(id='annot-duration-input', type='number', value=2.0, placeholder='Duration (s)', style={'width': '100%', 'padding': '6px', 'backgroundColor': '#12141C', 'color': '#FFF', 'border': f'1px solid {BORDER_COLOR}', 'borderRadius': '4px', 'marginTop': '4px'})
            ]),
            html.Div([
                html.Label("Action:", style={'fontSize': '11px', 'color': '#A0AEC0', 'visibility': 'hidden'}),
                html.Button('➕ Add Annotation', id='add-annot-btn', n_clicks=0, style={'width': '100%', 'padding': '7px', 'backgroundColor': '#00897B', 'color': '#FFF', 'border': 'none', 'borderRadius': '4px', 'cursor': 'pointer', 'fontSize': '12px', 'fontWeight': 'bold'})
            ])
        ]),

        # Annotation Table & Exporters
        html.Div(id='annotation-table-container', children=[
            html.P("No annotations added yet for this session.", style={'fontSize': '12px', 'color': '#8A99AD', 'fontStyle': 'italic'})
        ]),

        html.Div(style={'display': 'flex', 'gap': '10px', 'marginTop': '12px'}, children=[
            html.Button('💾 Export Annotations CSV/JSON', id='export-annot-btn', n_clicks=0, style={'padding': '8px 14px', 'backgroundColor': '#2A2F3D', 'color': '#FFF', 'border': 'none', 'borderRadius': '4px', 'cursor': 'pointer', 'fontSize': '11px'}),
            html.Button('✂️ Crop EEG by Annotations', id='crop-annot-btn', n_clicks=0, style={'padding': '8px 14px', 'backgroundColor': '#2A2F3D', 'color': '#FFF', 'border': 'none', 'borderRadius': '4px', 'cursor': 'pointer', 'fontSize': '11px'}),
            dcc.Download(id='download-annotations-file')
        ])
    ])
