import os
import glob
import traceback
import dash
from dash import dcc, html, Input, Output, State, ctx
import plotly.graph_objects as go
import pandas as pd
import numpy as np
import mne

from src.data_loader import load_boundary_data

app = dash.Dash(__name__, title="SLEEPMLTT Research EEG Viewer")

project_root = os.path.dirname(os.path.abspath(__file__))
excel_path = os.path.join(project_root, "extraction of sleep wake transition window.xlsx")
csv_path = os.path.join(project_root, "predictions.csv")

# Helper function for safe number parsing
def is_valid_num(val):
    if val is None or pd.isna(val):
        return False
    try:
        float(val)
        return True
    except (ValueError, TypeError):
        return False

def safe_float(val, default=0.0):
    if is_valid_num(val):
        return float(val)
    return default

# Load predictions if available
if os.path.exists(csv_path):
    try:
        preds_df = pd.read_csv(csv_path)
    except Exception:
        preds_df = pd.DataFrame(columns=['subject_id', 'transition_type', 'predicted_time', 'true_time', 'error'])
else:
    preds_df = pd.DataFrame(columns=['subject_id', 'transition_type', 'predicted_time', 'true_time', 'error'])

boundary_info = load_boundary_data(excel_path)
available_subjects = sorted(list(set(item['subject_id'] for item in boundary_info)))

# Dark clinical theme styles
DARK_BG = "#121214"
CARD_BG = "#1A1D24"
ACCENT_BLUE = "#00D2FF"
ACCENT_GREEN = "#00E676"
ACCENT_RED = "#FF5252"
TEXT_COLOR = "#E0E6ED"
BORDER_COLOR = "#2A2F3D"

app.layout = html.Div(style={
    'backgroundColor': DARK_BG,
    'color': TEXT_COLOR,
    'fontFamily': '"Inter", "Segoe UI", Roboto, sans-serif',
    'minHeight': '100vh',
    'padding': '20px'
}, children=[

    # Header Title
    html.Div(style={
        'display': 'flex',
        'justifyContent': 'space-between',
        'alignItems': 'center',
        'borderBottom': f'1px solid {BORDER_COLOR}',
        'paddingBottom': '15px',
        'marginBottom': '20px'
    }, children=[
        html.Div([
            html.H1("SLEEPMLTT Research EEG Viewer", style={'margin': 0, 'fontSize': '24px', 'fontWeight': '700', 'color': '#FFFFFF'}),
            html.P("Polysomnography (PSG) Signal & Dual Sleep Boundary Analyzer", style={'margin': '4px 0 0 0', 'fontSize': '13px', 'color': '#8A99AD'})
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

    # Control Panel (Grid Layout)
    html.Div(style={
        'display': 'grid',
        'gridTemplateColumns': 'repeat(auto-fit, minmax(280px, 1fr))',
        'gap': '15px',
        'marginBottom': '20px'
    }, children=[

        # Card 1: Recording & View Mode Selection
        html.Div(style={'backgroundColor': CARD_BG, 'padding': '16px', 'borderRadius': '8px', 'border': f'1px solid {BORDER_COLOR}'}, children=[
            html.H4("1. Recording & Range Mode", style={'marginTop': 0, 'marginBottom': '12px', 'fontSize': '14px', 'color': ACCENT_BLUE}),
            
            html.Label("Subject ID:", style={'fontSize': '12px', 'color': '#A0AEC0'}),
            dcc.Dropdown(
                id='subject-dropdown',
                options=[{'label': s, 'value': s} for s in available_subjects],
                value=available_subjects[0] if available_subjects else None,
                clearable=False,
                style={'color': '#000', 'marginTop': '4px', 'marginBottom': '12px'}
            ),
            
            html.Label("View Mode:", style={'fontSize': '12px', 'color': '#A0AEC0'}),
            dcc.RadioItems(
                id='view-mode',
                options=[
                    {'label': ' Full ANPHY Recording (Whole Night)', 'value': 'full'},
                    {'label': ' Sleep Onset Window', 'value': 'so_win'},
                    {'label': ' Awakening Window', 'value': 'aw_win'}
                ],
                value='full',
                labelStyle={'display': 'block', 'margin': '4px 0', 'fontSize': '13px', 'cursor': 'pointer'}
            ),
        ]),

        # Card 2: Navigation & PSG Epoch Paging
        html.Div(style={'backgroundColor': CARD_BG, 'padding': '16px', 'borderRadius': '8px', 'border': f'1px solid {BORDER_COLOR}'}, children=[
            html.H4("2. PSG Navigation & Epochs", style={'marginTop': 0, 'marginBottom': '12px', 'fontSize': '14px', 'color': ACCENT_BLUE}),
            
            html.Label("Epoch Window Size:", style={'fontSize': '12px', 'color': '#A0AEC0'}),
            dcc.Dropdown(
                id='epoch-size-dropdown',
                options=[
                    {'label': '10 Seconds', 'value': 10},
                    {'label': '30 Seconds (Standard PSG Epoch)', 'value': 30},
                    {'label': '60 Seconds (1 Min)', 'value': 60},
                    {'label': '300 Seconds (5 Min Window)', 'value': 300},
                    {'label': 'Full Selected Range', 'value': 0}
                ],
                value=300,
                clearable=False,
                style={'color': '#000', 'marginTop': '4px', 'marginBottom': '12px'}
            ),

            html.Div(style={'display': 'flex', 'gap': '8px', 'marginBottom': '10px'}, children=[
                html.Button('<< Prev Page', id='prev-btn', n_clicks=0, style={'flex': 1, 'padding': '8px', 'backgroundColor': '#2A2F3D', 'color': '#FFF', 'border': 'none', 'borderRadius': '4px', 'cursor': 'pointer'}),
                html.Button('Next Page >>', id='next-btn', n_clicks=0, style={'flex': 1, 'padding': '8px', 'backgroundColor': '#2A2F3D', 'color': '#FFF', 'border': 'none', 'borderRadius': '4px', 'cursor': 'pointer'}),
            ]),

            html.Div(style={'display': 'flex', 'gap': '8px'}, children=[
                html.Button('🎯 Jump to Sleep Onset', id='jump-so-btn', n_clicks=0, style={'flex': 1, 'padding': '6px', 'backgroundColor': '#0D47A1', 'color': '#FFF', 'border': 'none', 'borderRadius': '4px', 'cursor': 'pointer', 'fontSize': '11px'}),
                html.Button('🎯 Jump to Awakening', id='jump-aw-btn', n_clicks=0, style={'flex': 1, 'padding': '6px', 'backgroundColor': '#1B5E20', 'color': '#FFF', 'border': 'none', 'borderRadius': '4px', 'cursor': 'pointer', 'fontSize': '11px'}),
            ])
        ]),

        # Card 3: Signal Conditioning & Gain
        html.Div(style={'backgroundColor': CARD_BG, 'padding': '16px', 'borderRadius': '8px', 'border': f'1px solid {BORDER_COLOR}'}, children=[
            html.H4("3. Display & Filter Settings", style={'marginTop': 0, 'marginBottom': '12px', 'fontSize': '14px', 'color': ACCENT_BLUE}),
            
            html.Div(style={'display': 'flex', 'justifyContent': 'space-between', 'alignItems': 'center'}, children=[
                html.Label("Channel Gain (µV Offset):", style={'fontSize': '12px', 'color': '#A0AEC0'}),
                html.Span(id='gain-val-label', children="200 µV", style={'fontSize': '12px', 'color': ACCENT_BLUE, 'fontWeight': 'bold'})
            ]),
            dcc.Slider(
                id='gain-slider',
                min=50, max=1000, step=25, value=200,
                marks={50: '50', 200: '200', 500: '500', 1000: '1k'},
                tooltip={"placement": "bottom", "always_visible": False}
            ),

            html.Div(style={'display': 'flex', 'gap': '10px', 'marginTop': '10px'}, children=[
                html.Div(style={'flex': 1}, children=[
                    html.Label("High-pass:", style={'fontSize': '11px', 'color': '#A0AEC0'}),
                    dcc.Dropdown(
                        id='hp-filter',
                        options=[{'label': '0.1 Hz', 'value': 0.1}, {'label': '0.3 Hz', 'value': 0.3}, {'label': '0.5 Hz', 'value': 0.5}, {'label': 'Off', 'value': 0}],
                        value=0.3, clearable=False, style={'color': '#000'}
                    )
                ]),
                html.Div(style={'flex': 1}, children=[
                    html.Label("Low-pass:", style={'fontSize': '11px', 'color': '#A0AEC0'}),
                    dcc.Dropdown(
                        id='lp-filter',
                        options=[{'label': '15 Hz', 'value': 15}, {'label': '30 Hz', 'value': 30}, {'label': '35 Hz', 'value': 35}, {'label': 'Off', 'value': 0}],
                        value=35, clearable=False, style={'color': '#000'}
                    )
                ])
            ])
        ])
    ]),

    # Summary Metrics Card & Multi-Boundary Overview
    html.Div(id='metrics-panel', style={
        'backgroundColor': CARD_BG,
        'padding': '16px',
        'borderRadius': '8px',
        'border': f'1px solid {BORDER_COLOR}',
        'marginBottom': '20px'
    }),

    # Store state for current playback position
    dcc.Store(id='current-pos-store', data=0),

    # Graph Container
    dcc.Loading(
        id="graph-loading",
        type="circle",
        children=[
            dcc.Graph(
                id='eeg-graph',
                style={'height': '72vh', 'borderRadius': '8px', 'border': f'1px solid {BORDER_COLOR}'},
                config={'responsive': True, 'scrollZoom': True}
            )
        ]
    )
])

# Update Gain Display Label
@app.callback(
    Output('gain-val-label', 'children'),
    Input('gain-slider', 'value')
)
def update_gain_label(val):
    return f"{val} µV"

# Main Graph and Position Handler Callback
@app.callback(
    [Output('eeg-graph', 'figure'),
     Output('metrics-panel', 'children'),
     Output('header-status-badge', 'children'),
     Output('current-pos-store', 'data')],
    [Input('subject-dropdown', 'value'),
     Input('view-mode', 'value'),
     Input('epoch-size-dropdown', 'value'),
     Input('prev-btn', 'n_clicks'),
     Input('next-btn', 'n_clicks'),
     Input('jump-so-btn', 'n_clicks'),
     Input('jump-aw-btn', 'n_clicks'),
     Input('gain-slider', 'value'),
     Input('hp-filter', 'value'),
     Input('lp-filter', 'value')],
    [State('current-pos-store', 'data')]
)
def render_eeg(subject_id, view_mode, epoch_size, n_prev, n_next, n_jump_so, n_jump_aw, gain_step, hp_val, lp_val, current_pos):
    if not subject_id:
        return go.Figure(), "No subject selected.", "Idle", 0

    try:
        try:
            triggered_id = ctx.triggered_id if ctx.triggered_id else 'subject-dropdown'
        except Exception:
            triggered_id = 'subject-dropdown'

        # Get subject metadata from ground truth Excel
        subj_info = next((item for item in boundary_info if item["subject_id"] == subject_id), None)
        if not subj_info:
            return go.Figure(), f"No metadata found for {subject_id}.", "Error", 0

        so_true = subj_info.get('so_marker') if is_valid_num(subj_info.get('so_marker')) else None
        aw_true = subj_info.get('aw_marker') if is_valid_num(subj_info.get('aw_marker')) else None

        # Get model predictions from predictions.csv
        so_pred, aw_pred = None, None
        so_err, aw_err = None, None

        if not preds_df.empty:
            so_row = preds_df[(preds_df['subject_id'] == subject_id) & (preds_df['transition_type'] == 'wake_to_sleep')]
            if not so_row.empty and is_valid_num(so_row.iloc[0]['predicted_time']):
                so_pred = float(so_row.iloc[0]['predicted_time'])
                so_err = float(so_row.iloc[0]['error']) if is_valid_num(so_row.iloc[0]['error']) else None

            aw_row = preds_df[(preds_df['subject_id'] == subject_id) & (preds_df['transition_type'] == 'sleep_to_wake')]
            if not aw_row.empty and is_valid_num(aw_row.iloc[0]['predicted_time']):
                aw_pred = float(aw_row.iloc[0]['predicted_time'])
                aw_err = float(aw_row.iloc[0]['error']) if is_valid_num(aw_row.iloc[0]['error']) else None

        # Locate raw EDF file in ANPHY DATA
        anphy_data_dir = os.path.join(project_root, "ANPHY DATA")
        edf_search = glob.glob(os.path.join(anphy_data_dir, subject_id, "**", "*.edf"), recursive=True)

        if not edf_search:
            return go.Figure(), f"EDF recording file for {subject_id} not found in ANPHY DATA folder.", "Error", 0

        edf_path = edf_search[0]

        # Target channels to filter at EDF header load level (prevents MNE 22.3GB 93-channel allocation)
        target_channels = ['C3', 'C4', 'Cz', 'F3', 'F4', 'O1', 'O2', 'EEG C3-A2', 'EEG C4-A1', 'EEG C3-LE', 'EEG C4-LE', 'EEG Cz-LE', 'EEG F3-LE', 'EEG F4-LE', 'EEG O1-LE', 'EEG O2-LE']
        
        try:
            raw = mne.io.read_raw_edf(edf_path, include=target_channels, preload=False, verbose=False)
        except Exception:
            raw = mne.io.read_raw_edf(edf_path, preload=False, verbose=False)

        rec_duration = float(raw.times[-1])
        sfreq = float(raw.info['sfreq'])

        # Determine Base Range based on View Mode
        if view_mode == 'so_win':
            base_start = safe_float(subj_info.get('so_window_start'), 0.0)
            base_end = safe_float(subj_info.get('so_window_end'), min(base_start + 1200, rec_duration))
        elif view_mode == 'aw_win':
            base_start = safe_float(subj_info.get('aw_window_start'), max(0.0, rec_duration - 1200))
            base_end = safe_float(subj_info.get('aw_window_end'), rec_duration)
        else: # full recording
            base_start = 0.0
            base_end = rec_duration

        curr_pos = safe_float(current_pos, base_start)

        # Handle Navigation Triggers
        if triggered_id in ['subject-dropdown', 'view-mode']:
            new_pos = base_start
        elif triggered_id == 'jump-so-btn' and so_true is not None:
            new_pos = max(0.0, so_true - (epoch_size if epoch_size > 0 else 300) / 2)
        elif triggered_id == 'jump-aw-btn' and aw_true is not None:
            new_pos = max(0.0, aw_true - (epoch_size if epoch_size > 0 else 300) / 2)
        elif triggered_id == 'prev-btn':
            step = float(epoch_size if epoch_size > 0 else 30)
            new_pos = max(base_start, curr_pos - step)
        elif triggered_id == 'next-btn':
            step = float(epoch_size if epoch_size > 0 else 30)
            new_pos = min(base_end - step, curr_pos + step)
        else:
            new_pos = curr_pos

        # Determine current window boundary
        if epoch_size > 0:
            win_start = new_pos
            win_end = min(base_end, new_pos + epoch_size)
        else:
            win_start = base_start
            win_end = base_end

        # Crop range
        crop_tmax = min(win_end, rec_duration - 1e-3)
        crop_tmin = max(0.0, min(win_start, crop_tmax - 0.1))

        # 1. Pick target channels FIRST from un-preloaded raw metadata
        target_channels = ['C3', 'C4', 'Cz', 'F3', 'F4', 'O1', 'O2', 'EEG C3-A2', 'EEG C4-A1']
        avail_chans = [ch for ch in target_channels if ch in raw.ch_names]
        if not avail_chans:
            avail_chans = raw.ch_names[:min(6, len(raw.ch_names))]

        # Convert timestamps to sample indices for partial binary reading
        start_sample = int(crop_tmin * sfreq)
        stop_sample = int(crop_tmax * sfreq)

        # 2. Read ONLY the 6 channels & requested time slice into memory (14MB vs 22.3GB!)
        data, times = raw.get_data(picks=avail_chans, start=start_sample, stop=stop_sample, return_times=True)
        abs_times = times

        # 3. Fast signal filtering on loaded numpy array if window is <= 1800s
        l_freq = float(hp_val) if hp_val > 0 else None
        h_freq = float(lp_val) if lp_val > 0 else None
        if (l_freq or h_freq) and (crop_tmax - crop_tmin <= 1800) and data.shape[1] > 100:
            import scipy.signal
            nyq = 0.5 * sfreq
            if l_freq and h_freq and l_freq < h_freq < nyq:
                b, a = scipy.signal.butter(3, [l_freq / nyq, h_freq / nyq], btype='bandpass')
                data = scipy.signal.filtfilt(b, a, data, axis=1)
            elif l_freq and l_freq < nyq:
                b, a = scipy.signal.butter(3, l_freq / nyq, btype='highpass')
                data = scipy.signal.filtfilt(b, a, data, axis=1)
            elif h_freq and h_freq < nyq:
                b, a = scipy.signal.butter(3, h_freq / nyq, btype='lowpass')
                data = scipy.signal.filtfilt(b, a, data, axis=1)

        # Smart Downsampling for Plotly Smooth Performance (~4000 points max per trace)
        max_pts = 4000
        if len(abs_times) > max_pts:
            ds_factor = int(np.ceil(len(abs_times) / max_pts))
            data = data[:, ::ds_factor]
            abs_times = abs_times[::ds_factor]

        # Create Plotly Figure
        fig = go.Figure()
        num_ch = len(avail_chans)

        # Color palette for EEG traces
        trace_colors = ['#00E5FF', '#76FF03', '#FFD600', '#FF4081', '#E040FB', '#00E676', '#FFAB00']

        for i, ch_name in enumerate(avail_chans):
            ch_offset = (num_ch - i - 1) * gain_step
            uV_data = (data[i] * 1e6) + ch_offset
            
            color = trace_colors[i % len(trace_colors)]
            fig.add_trace(go.Scattergl(
                x=abs_times,
                y=uV_data,
                mode='lines',
                name=ch_name,
                line=dict(color=color, width=1.2),
                hoverinfo='x+name'
            ))

        # Boundary Shapes & Annotations
        shapes = []
        annotations = []
        y_min = -gain_step * 0.5
        y_max = max(100.0, num_ch * gain_step)

        # 1. Sleep Onset True (Solid Blue)
        if so_true is not None and win_start <= so_true <= win_end:
            shapes.append(dict(
                type="line", x0=so_true, y0=y_min, x1=so_true, y1=y_max,
                line=dict(color="#1E88E5", width=3, dash="solid")
            ))
            annotations.append(dict(
                x=so_true, y=y_max, text="★ Sleep Onset (True)", showarrow=True, arrowhead=2,
                ax=0, ay=-35, font=dict(color="#FFFFFF", size=11, family="sans-serif"), bgcolor="#0D47A1"
            ))

        # 2. Sleep Onset Predicted (Dashed Cyan)
        if so_pred is not None and win_start <= so_pred <= win_end:
            shapes.append(dict(
                type="line", x0=so_pred, y0=y_min, x1=so_pred, y1=y_max,
                line=dict(color="#00E5FF", width=2.5, dash="dash")
            ))
            annotations.append(dict(
                x=so_pred, y=y_max * 0.85, text=f"Pred Onset ({so_pred:.1f}s)", showarrow=True, arrowhead=2,
                ax=40, ay=-25, font=dict(color="#00E5FF", size=10), bgcolor="#004D40"
            ))

        # 3. Awakening True (Solid Green)
        if aw_true is not None and win_start <= aw_true <= win_end:
            shapes.append(dict(
                type="line", x0=aw_true, y0=y_min, x1=aw_true, y1=y_max,
                line=dict(color="#00E676", width=3, dash="solid")
            ))
            annotations.append(dict(
                x=aw_true, y=y_max, text="★ Awakening (True)", showarrow=True, arrowhead=2,
                ax=0, ay=-35, font=dict(color="#FFFFFF", size=11, family="sans-serif"), bgcolor="#1B5E20"
            ))

        # 4. Awakening Predicted (Dashed Red/Coral)
        if aw_pred is not None and win_start <= aw_pred <= win_end:
            shapes.append(dict(
                type="line", x0=aw_pred, y0=y_min, x1=aw_pred, y1=y_max,
                line=dict(color="#FF5252", width=2.5, dash="dash")
            ))
            annotations.append(dict(
                x=aw_pred, y=y_max * 0.85, text=f"Pred Awakening ({aw_pred:.1f}s)", showarrow=True, arrowhead=2,
                ax=-40, ay=-25, font=dict(color="#FF5252", size=10), bgcolor="#B71C1C"
            ))

        # Layout Aesthetics
        fig.update_layout(
            paper_bgcolor=CARD_BG,
            plot_bgcolor='#0E1015',
            margin=dict(l=60, r=30, t=30, b=40),
            xaxis=dict(
                title=dict(text="Time (seconds)", font=dict(color=TEXT_COLOR)),
                gridcolor='#1F2430',
                zerolinecolor='#1F2430',
                tickfont=dict(color=TEXT_COLOR),
                range=[crop_tmin, crop_tmax]
            ),
            yaxis=dict(
                showgrid=True,
                gridcolor='#1F2430',
                tickvals=[(num_ch - i - 1) * gain_step for i in range(num_ch)],
                ticktext=avail_chans,
                tickfont=dict(color='#FFFFFF', size=12, family="monospace"),
                range=[y_min, y_max + gain_step * 0.5]
            ),
            shapes=shapes,
            annotations=annotations,
            hovermode="x unified",
            showlegend=False
        )

        # Metrics Summary Cards HTML
        metrics_html = html.Div(style={'display': 'grid', 'gridTemplateColumns': 'repeat(auto-fit, minmax(200px, 1fr))', 'gap': '15px'}, children=[
            
            # Subject Card
            html.Div([
                html.Div("SUBJECT & RECORDING", style={'fontSize': '11px', 'color': '#8A99AD', 'fontWeight': 'bold'}),
                html.Div(f"{subject_id}", style={'fontSize': '18px', 'fontWeight': 'bold', 'color': '#FFF', 'marginTop': '4px'}),
                html.Div(f"Duration: {rec_duration/3600:.2f} hrs ({rec_duration:.0f}s) | Fs: {sfreq:.0f} Hz", style={'fontSize': '11px', 'color': '#A0AEC0', 'marginTop': '2px'})
            ]),

            # Current View Card
            html.Div([
                html.Div("CURRENT WINDOW RANGE", style={'fontSize': '11px', 'color': '#8A99AD', 'fontWeight': 'bold'}),
                html.Div(f"{crop_tmin:.1f}s — {crop_tmax:.1f}s", style={'fontSize': '16px', 'fontWeight': 'bold', 'color': ACCENT_BLUE, 'marginTop': '4px'}),
                html.Div(f"Span: {crop_tmax - crop_tmin:.1f} seconds", style={'fontSize': '11px', 'color': '#A0AEC0', 'marginTop': '2px'})
            ]),

            # Sleep Onset Boundary Card
            html.Div([
                html.Div("SLEEP ONSET (WAKE → SLEEP)", style={'fontSize': '11px', 'color': '#8A99AD', 'fontWeight': 'bold'}),
                html.Div([
                    html.Span("True: ", style={'color': '#A0AEC0', 'fontSize': '12px'}),
                    html.Span(f"{so_true:.1f}s" if so_true is not None else "N/A", style={'color': '#1E88E5', 'fontWeight': 'bold', 'marginRight': '10px'}),
                    html.Span("Pred: ", style={'color': '#A0AEC0', 'fontSize': '12px'}),
                    html.Span(f"{so_pred:.1f}s" if so_pred is not None else "N/A", style={'color': '#00E5FF', 'fontWeight': 'bold'})
                ], style={'marginTop': '4px'}),
                html.Div(f"Error: {so_err:.1f} seconds" if so_err is not None else "Error: N/A", style={'fontSize': '11px', 'color': ACCENT_GREEN if (so_err and so_err<=30) else ACCENT_RED, 'marginTop': '2px', 'fontWeight': '600'})
            ]),

            # Awakening Boundary Card
            html.Div([
                html.Div("AWAKENING (SLEEP → WAKE)", style={'fontSize': '11px', 'color': '#8A99AD', 'fontWeight': 'bold'}),
                html.Div([
                    html.Span("True: ", style={'color': '#A0AEC0', 'fontSize': '12px'}),
                    html.Span(f"{aw_true:.1f}s" if aw_true is not None else "N/A", style={'color': '#00E676', 'fontWeight': 'bold', 'marginRight': '10px'}),
                    html.Span("Pred: ", style={'color': '#A0AEC0', 'fontSize': '12px'}),
                    html.Span(f"{aw_pred:.1f}s" if aw_pred is not None else "N/A", style={'color': '#FF5252', 'fontWeight': 'bold'})
                ], style={'marginTop': '4px'}),
                html.Div(f"Error: {aw_err:.1f} seconds" if aw_err is not None else "Error: N/A", style={'fontSize': '11px', 'color': ACCENT_GREEN if (aw_err and aw_err<=30) else ACCENT_RED, 'marginTop': '2px', 'fontWeight': '600'})
            ])
        ])

        status_str = f"Rendering {subject_id} [{crop_tmin:.0f}s - {crop_tmax:.0f}s]"

        return fig, metrics_html, status_str, new_pos

    except Exception as e:
        err_msg = str(e)
        tb_str = traceback.format_exc()
        print(f"Error rendering EEG: {err_msg}\n{tb_str}")
        
        error_fig = go.Figure()
        error_fig.add_annotation(
            text=f"<b>Error rendering EEG:</b><br>{err_msg}",
            xref="paper", yref="paper",
            x=0.5, y=0.5, showarrow=False,
            font=dict(color="#FF5252", size=14)
        )
        error_fig.update_layout(paper_bgcolor=CARD_BG, plot_bgcolor='#0E1015')

        error_metrics = html.Div([
            html.H4("Execution Exception Details", style={'color': ACCENT_RED, 'margin': 0}),
            html.Pre(tb_str, style={'color': '#FF8A80', 'backgroundColor': '#1E0000', 'padding': '10px', 'borderRadius': '4px', 'overflowX': 'auto', 'fontSize': '11px'})
        ])

        return error_fig, error_metrics, "Error Occurred", 0

if __name__ == '__main__':
    app.run(debug=True, port=8050)
