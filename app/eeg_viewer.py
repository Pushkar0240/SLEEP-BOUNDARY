import os
import sys
import glob
import json
import base64
import tempfile
import traceback
import dash
from dash import dcc, html, Input, Output, State, ctx
import plotly.graph_objects as go
import pandas as pd
import numpy as np
import mne
import scipy.signal

# Add project root to sys.path
project_root = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
if project_root not in sys.path:
    sys.path.insert(0, project_root)

from configs.config import PathConfig, ProjectConfig
from src.data_loader import load_boundary_data
from src.features import compute_psd, compute_band_powers
from app.components.file_upload import create_file_upload_header
from app.components.trace_view import create_trace_controls
from app.components.filter_panel import create_filter_panel
from app.components.montage_controls import create_montage_panel, save_custom_montage, load_saved_montages
from app.components.annotation_panel import create_annotation_panel
from app.components.hypnogram import create_hypnogram_panel
from app.components.spectral_view import create_spectral_panel
from app.components.export_panel import create_export_panel

path_cfg = PathConfig()
cfg = ProjectConfig()

# Paths
excel_path = path_cfg.boundary_info_path
if not os.path.exists(excel_path):
    excel_path = os.path.join(project_root, "extraction of sleep wake transition window.xlsx")

csv_path = os.path.join(path_cfg.predictions_dir, "predictions.csv")
if not os.path.exists(csv_path):
    csv_path = os.path.join(project_root, "predictions.csv")

# Load predictions dataframe
if os.path.exists(csv_path):
    try:
        preds_df = pd.read_csv(csv_path)
    except Exception:
        preds_df = pd.DataFrame(columns=['subject_id', 'transition_type', 'predicted_time', 'true_time', 'error'])
else:
    preds_df = pd.DataFrame(columns=['subject_id', 'transition_type', 'predicted_time', 'true_time', 'error'])

boundary_info = load_boundary_data(excel_path)
available_subjects = sorted(list(set(item['subject_id'] for item in boundary_info)))

# Dash Application Setup
app = dash.Dash(__name__, title="SLEEPMLTT Research EEG Viewer")
server = app.server

DARK_BG = "#121214"
CARD_BG = "#1A1D24"
ACCENT_BLUE = "#00D2FF"
ACCENT_GREEN = "#00E676"
ACCENT_RED = "#FF5252"
BORDER_COLOR = "#2A2F3D"
TEXT_COLOR = "#E0E6ED"

# Main Layout
app.layout = html.Div(style={
    'backgroundColor': DARK_BG,
    'color': TEXT_COLOR,
    'fontFamily': '"Inter", "Segoe UI", Roboto, sans-serif',
    'minHeight': '100vh',
    'padding': '20px'
}, children=[

    # 1. Header & Upload Section
    create_file_upload_header(available_subjects),

    # 2. Main Signal Trace Controls & Panels Grid
    create_trace_controls(),

    html.Div(style={
        'display': 'grid',
        'gridTemplateColumns': '1fr 1fr 1fr',
        'gap': '15px',
        'marginBottom': '20px'
    }, children=[
        create_filter_panel(),
        create_montage_panel(),
        create_export_panel()
    ]),

    # 3. Metrics Panel
    html.Div(id='metrics-panel', style={
        'backgroundColor': CARD_BG,
        'padding': '16px',
        'borderRadius': '8px',
        'border': f'1px solid {BORDER_COLOR}',
        'marginBottom': '20px'
    }),

    # 4. Stores for state management
    dcc.Store(id='current-pos-store', data=0),
    dcc.Store(id='custom-uploaded-path', data=None),
    dcc.Store(id='annotations-store', data=[]),

    # 5. Primary EEG Signal Graph
    dcc.Loading(
        id="graph-loading",
        type="circle",
        children=[
            dcc.Graph(
                id='eeg-graph',
                style={'height': '68vh', 'borderRadius': '8px', 'border': f'1px solid {BORDER_COLOR}'},
                config={'responsive': True, 'scrollZoom': True}
            )
        ]
    ),

    html.Div(style={'height': '20px'}),

    # 6. Hypnogram Strip Graph Component
    create_hypnogram_panel(),

    html.Div(style={'height': '20px'}),

    # 7. Interactive Annotation Panel
    create_annotation_panel(),

    html.Div(style={'height': '20px'}),

    # 8. Spectral Analysis Tabs Component
    create_spectral_panel()
])

# Helper for safe number handling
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

# Save Custom Montage Callback
@app.callback(
    Output('montage-dropdown', 'options'),
    Input('save-montage-btn', 'n_clicks'),
    [State('montage-name-input', 'value'),
     State('custom-montage-input', 'value')]
)
def handle_save_montage(n_clicks, name, pair_str):
    if n_clicks > 0 and name and pair_str:
        save_custom_montage(name, pair_str)
    
    saved = load_saved_montages()
    base_options = [
        {'label': 'Raw Channel Referencing', 'value': 'raw'},
        {'label': 'Average EEG Reference (CAR)', 'value': 'average'},
        {'label': 'Standard Longitudinal Bipolar', 'value': 'bipolar'}
    ]
    custom_options = [{'label': f"Custom: {k}", 'value': f"custom_{k}"} for k in saved.keys()]
    return base_options + custom_options

# Handle File Upload Callback
@app.callback(
    Output('custom-uploaded-path', 'data'),
    Input('upload-edf-data', 'contents'),
    State('upload-edf-data', 'filename')
)
def handle_upload(contents, filename):
    if contents is not None and filename.endswith('.edf'):
        content_type, content_string = contents.split(',')
        decoded = base64.b64decode(content_string)
        temp_dir = tempfile.gettempdir()
        save_path = os.path.join(temp_dir, filename)
        with open(save_path, 'wb') as f:
            f.write(decoded)
        return save_path
    return None

# Update Gain Display Label
@app.callback(
    Output('gain-val-label', 'children'),
    Input('gain-slider', 'value')
)
def update_gain_label(val):
    return f"{val} µV"

# Main EEG Graph Callback
@app.callback(
    [Output('eeg-graph', 'figure'),
     Output('metrics-panel', 'children'),
     Output('header-status-badge', 'children'),
     Output('current-pos-store', 'data')],
    [Input('subject-dropdown', 'value'),
     Input('custom-uploaded-path', 'data'),
     Input('view-mode', 'value'),
     Input('epoch-size-dropdown', 'value'),
     Input('prev-btn', 'n_clicks'),
     Input('next-btn', 'n_clicks'),
     Input('jump-so-btn', 'n_clicks'),
     Input('jump-aw-btn', 'n_clicks'),
     Input('gain-slider', 'value'),
     Input('hp-filter', 'value'),
     Input('lp-filter', 'value'),
     Input('notch-filter', 'value'),
     Input('montage-dropdown', 'value'),
     Input('annotations-store', 'data')],
    [State('current-pos-store', 'data')]
)
def render_eeg(subject_id, uploaded_path, view_mode, epoch_size, n_prev, n_next, n_jump_so, n_jump_aw, gain_step, hp_val, lp_val, notch_val, montage_mode, annots, current_pos):
    try:
        try:
            triggered_id = ctx.triggered_id if ctx.triggered_id else 'subject-dropdown'
        except Exception:
            triggered_id = 'subject-dropdown'

        # Locate EDF File
        edf_path = None
        if uploaded_path and os.path.exists(uploaded_path):
            edf_path = uploaded_path
            subject_id = os.path.basename(uploaded_path)
        else:
            anphy_data_dir = path_cfg.data_dir
            if not os.path.exists(anphy_data_dir):
                anphy_data_dir = os.path.join(project_root, "ANPHY DATA")
            edf_search = glob.glob(os.path.join(anphy_data_dir, subject_id, "**", "*.edf"), recursive=True)
            if edf_search:
                edf_path = edf_search[0]

        if not edf_path:
            return go.Figure(), f"No EDF recording found for {subject_id}.", "Error", 0

        # Read EDF Metadata safely
        target_channels = ['C3', 'C4', 'Cz', 'F3', 'F4', 'O1', 'O2', 'EEG C3-A2', 'EEG C4-A1', 'EEG C3-LE', 'EEG C4-LE']
        try:
            raw = mne.io.read_raw_edf(edf_path, include=target_channels, preload=False, verbose=False)
        except Exception:
            raw = mne.io.read_raw_edf(edf_path, preload=False, verbose=False)

        rec_duration = float(raw.times[-1])
        sfreq = float(raw.info['sfreq'])

        # Boundary Markers
        subj_info = next((item for item in boundary_info if item["subject_id"] == subject_id), {})
        so_true = subj_info.get('so_marker') if is_valid_num(subj_info.get('so_marker')) else None
        aw_true = subj_info.get('aw_marker') if is_valid_num(subj_info.get('aw_marker')) else None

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

        # Determine Range
        if view_mode == 'so_win':
            base_start = safe_float(subj_info.get('so_window_start'), 0.0)
            base_end = safe_float(subj_info.get('so_window_end'), min(base_start + 1200, rec_duration))
        elif view_mode == 'aw_win':
            base_start = safe_float(subj_info.get('aw_window_start'), max(0.0, rec_duration - 1200))
            base_end = safe_float(subj_info.get('aw_window_end'), rec_duration)
        else:
            base_start = 0.0
            base_end = rec_duration

        curr_pos = safe_float(current_pos, base_start)

        if triggered_id in ['subject-dropdown', 'view-mode', 'upload-edf-data']:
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

        if epoch_size > 0:
            win_start = new_pos
            win_end = min(base_end, new_pos + epoch_size)
        else:
            win_start = base_start
            win_end = base_end

        crop_tmax = min(win_end, rec_duration - 1e-3)
        crop_tmin = max(0.0, min(win_start, crop_tmax - 0.1))

        # Pick EEG channels
        avail_chans = [ch for ch in target_channels if ch in raw.ch_names]
        if not avail_chans:
            avail_chans = raw.ch_names[:min(6, len(raw.ch_names))]

        start_sample = int(crop_tmin * sfreq)
        stop_sample = int(crop_tmax * sfreq)

        data, times = raw.get_data(picks=avail_chans, start=start_sample, stop=stop_sample, return_times=True)
        abs_times = times

        # Apply Real-time Filtering via scipy.signal
        l_freq = float(hp_val) if hp_val > 0 else None
        h_freq = float(lp_val) if lp_val > 0 else None
        notch = float(notch_val) if notch_val > 0 else None

        if (l_freq or h_freq or notch) and (crop_tmax - crop_tmin <= 1800) and data.shape[1] > 100:
            nyq = 0.5 * sfreq
            if notch and notch < nyq:
                b_notch, a_notch = scipy.signal.iirnotch(notch / nyq, Q=30)
                data = scipy.signal.filtfilt(b_notch, a_notch, data, axis=1)

            if l_freq and h_freq and l_freq < h_freq < nyq:
                b, a = scipy.signal.butter(3, [l_freq / nyq, h_freq / nyq], btype='bandpass')
                data = scipy.signal.filtfilt(b, a, data, axis=1)
            elif l_freq and l_freq < nyq:
                b, a = scipy.signal.butter(3, l_freq / nyq, btype='highpass')
                data = scipy.signal.filtfilt(b, a, data, axis=1)
            elif h_freq and h_freq < nyq:
                b, a = scipy.signal.butter(3, h_freq / nyq, btype='lowpass')
                data = scipy.signal.filtfilt(b, a, data, axis=1)

        # Apply Montages
        if montage_mode == 'average' and data.shape[0] > 1:
            avg_ref = np.mean(data, axis=0, keepdims=True)
            data = data - avg_ref

        # Downsample for Scattergl graph speed
        max_pts = 4000
        if len(abs_times) > max_pts:
            ds_factor = int(np.ceil(len(abs_times) / max_pts))
            data = data[:, ::ds_factor]
            abs_times = abs_times[::ds_factor]

        fig = go.Figure()
        num_ch = len(avail_chans)
        trace_colors = ['#00E5FF', '#76FF03', '#FFD600', '#FF4081', '#E040FB', '#00E676']

        for i, ch_name in enumerate(avail_chans):
            ch_offset = (num_ch - i - 1) * gain_step
            uV_data = (data[i] * 1e6) + ch_offset
            fig.add_trace(go.Scattergl(
                x=abs_times, y=uV_data, mode='lines', name=ch_name,
                line=dict(color=trace_colors[i % len(trace_colors)], width=1.2),
                hoverinfo='x+name'
            ))

        # Add Annotations & Boundaries
        shapes, annotations_fig = [], []
        y_min = -gain_step * 0.5
        y_max = max(100.0, num_ch * gain_step)

        if so_true is not None and win_start <= so_true <= win_end:
            shapes.append(dict(type="line", x0=so_true, y0=y_min, x1=so_true, y1=y_max, line=dict(color="#1E88E5", width=3)))
            annotations_fig.append(dict(x=so_true, y=y_max, text="★ Sleep Onset (True)", showarrow=True, arrowhead=2, ax=0, ay=-35, font=dict(color="#FFF", size=11), bgcolor="#0D47A1"))

        if aw_true is not None and win_start <= aw_true <= win_end:
            shapes.append(dict(type="line", x0=aw_true, y0=y_min, x1=aw_true, y1=y_max, line=dict(color="#00E676", width=3)))
            annotations_fig.append(dict(x=aw_true, y=y_max, text="★ Awakening (True)", showarrow=True, arrowhead=2, ax=0, ay=-35, font=dict(color="#FFF", size=11), bgcolor="#1B5E20"))

        if annots:
            for item in annots:
                a_onset = float(item['onset'])
                if win_start <= a_onset <= win_end:
                    shapes.append(dict(type="line", x0=a_onset, y0=y_min, x1=a_onset, y1=y_max, line=dict(color="#FFD600", width=2, dash="dash")))
                    annotations_fig.append(dict(x=a_onset, y=y_max*0.7, text=item['description'], showarrow=True, ax=0, ay=-20, font=dict(color="#FFD600", size=10), bgcolor="#3E2723"))

        fig.update_layout(
            paper_bgcolor=CARD_BG, plot_bgcolor='#0E1015',
            margin=dict(l=60, r=30, t=30, b=40),
            xaxis=dict(title=dict(text="Time (seconds)", font=dict(color=TEXT_COLOR)), gridcolor='#1F2430', range=[crop_tmin, crop_tmax]),
            yaxis=dict(showgrid=True, gridcolor='#1F2430', tickvals=[(num_ch - i - 1) * gain_step for i in range(num_ch)], ticktext=avail_chans, tickfont=dict(color='#FFF', size=12), range=[y_min, y_max + gain_step * 0.5]),
            shapes=shapes, annotations=annotations_fig, hovermode="x unified", showlegend=False
        )

        metrics_html = html.Div(style={'display': 'grid', 'gridTemplateColumns': 'repeat(auto-fit, minmax(200px, 1fr))', 'gap': '15px'}, children=[
            html.Div([
                html.Div("SUBJECT & RECORDING", style={'fontSize': '11px', 'color': '#8A99AD', 'fontWeight': 'bold'}),
                html.Div(f"{subject_id}", style={'fontSize': '18px', 'fontWeight': 'bold', 'color': '#FFF', 'marginTop': '4px'}),
                html.Div(f"Duration: {rec_duration/3600:.2f} hrs ({rec_duration:.0f}s) | Fs: {sfreq:.0f} Hz", style={'fontSize': '11px', 'color': '#A0AEC0', 'marginTop': '2px'})
            ]),
            html.Div([
                html.Div("CURRENT WINDOW", style={'fontSize': '11px', 'color': '#8A99AD', 'fontWeight': 'bold'}),
                html.Div(f"{crop_tmin:.1f}s — {crop_tmax:.1f}s", style={'fontSize': '16px', 'fontWeight': 'bold', 'color': ACCENT_BLUE, 'marginTop': '4px'}),
                html.Div(f"Span: {crop_tmax - crop_tmin:.1f}s", style={'fontSize': '11px', 'color': '#A0AEC0', 'marginTop': '2px'})
            ])
        ])

        status_str = f"Streaming {subject_id} [{crop_tmin:.0f}s - {crop_tmax:.0f}s]"
        return fig, metrics_html, status_str, new_pos

    except Exception as e:
        tb_str = traceback.format_exc()
        error_fig = go.Figure()
        error_fig.add_annotation(text=f"Error rendering EEG: {str(e)}", xref="paper", yref="paper", x=0.5, y=0.5, showarrow=False, font=dict(color=ACCENT_RED, size=14))
        error_fig.update_layout(paper_bgcolor=CARD_BG, plot_bgcolor='#0E1015')
        return error_fig, html.Pre(tb_str, style={'color': '#FF8A80'}), "Error", 0

# Spectral Tabs Callback
@app.callback(
    Output('spectral-graph', 'figure'),
    [Input('spectral-tabs', 'value'),
     Input('subject-dropdown', 'value'),
     Input('custom-uploaded-path', 'data')]
)
def render_spectral(tab_val, subject_id, uploaded_path):
    edf_path = uploaded_path if uploaded_path and os.path.exists(uploaded_path) else None
    if not edf_path:
        anphy_data_dir = path_cfg.data_dir
        if not os.path.exists(anphy_data_dir):
            anphy_data_dir = os.path.join(project_root, "ANPHY DATA")
        edf_search = glob.glob(os.path.join(anphy_data_dir, subject_id, "**", "*.edf"), recursive=True)
        if edf_search:
            edf_path = edf_search[0]

    if not edf_path:
        return go.Figure()

    try:
        raw = mne.io.read_raw_edf(edf_path, include=['C3', 'C4'], preload=False, verbose=False)
        sfreq = raw.info['sfreq']
        data, times = raw.get_data(start=0, stop=int(min(raw.times[-1], 300)*sfreq), return_times=True)
        sig = data[0]

        fig = go.Figure()

        if tab_val == 'tab-psd':
            freqs, psd = scipy.signal.welch(sig, fs=sfreq, nperseg=int(sfreq*2))
            fig.add_trace(go.Scatter(x=freqs[freqs<=45], y=10*np.log10(psd[freqs<=45]+1e-12), mode='lines', name='C3 PSD (dB)'))
            fig.update_layout(title="Welch Power Spectral Density (C3 Channel)", xaxis_title="Frequency (Hz)", yaxis_title="Power (dB/Hz)", paper_bgcolor=CARD_BG, plot_bgcolor='#0E1015', font=dict(color=TEXT_COLOR))
        elif tab_val == 'tab-spectrogram':
            f, t, Sxx = scipy.signal.spectrogram(sig, fs=sfreq, nperseg=int(sfreq*4))
            f_mask = f <= 35
            fig.add_trace(go.Heatmap(z=10*np.log10(Sxx[f_mask, :]+1e-12), x=t, y=f[f_mask], colorscale='Viridis'))
            fig.update_layout(title="Spectrogram Heatmap (0-35 Hz)", xaxis_title="Time (s)", yaxis_title="Frequency (Hz)", paper_bgcolor=CARD_BG, plot_bgcolor='#0E1015', font=dict(color=TEXT_COLOR))
        else: # Band powers over time
            epochs_data = sig.reshape(-1, int(sfreq*5)) if len(sig) >= int(sfreq*5) else [sig]
            bands = {'delta': (0.5, 4.0), 'theta': (4.0, 8.0), 'alpha': (8.0, 13.0), 'beta': (13.0, 30.0), 'gamma': (30.0, 45.0)}
            feats = []
            for ep in epochs_data:
                if len(ep) == int(sfreq*5):
                    freqs, psd = compute_psd(ep, fs=sfreq)
                    bp = compute_band_powers(psd, freqs, bands)
                    feats.append(bp)
            if feats:
                df_feats = pd.DataFrame(feats)
                time_ax = np.arange(len(df_feats)) * 5
                for col in df_feats.columns[:5]:
                    fig.add_trace(go.Scatter(x=time_ax, y=df_feats[col], mode='lines', name=col.upper()))
            fig.update_layout(title="Band Powers Over Time (5s Epochs)", xaxis_title="Time (s)", yaxis_title="Power", paper_bgcolor=CARD_BG, plot_bgcolor='#0E1015', font=dict(color=TEXT_COLOR))

        return fig
    except Exception as e:
        fig = go.Figure()
        fig.add_annotation(text=f"Spectral Error: {e}", showarrow=False, font=dict(color=ACCENT_RED))
        fig.update_layout(paper_bgcolor=CARD_BG, plot_bgcolor='#0E1015')
        return fig

# Hypnogram Staging Callback
@app.callback(
    Output('hypnogram-graph', 'figure'),
    [Input('run-staging-btn', 'n_clicks'),
     Input('subject-dropdown', 'value'),
     Input('custom-uploaded-path', 'data')]
)
def render_hypnogram(n_clicks, subject_id, uploaded_path):
    fig = go.Figure()
    
    # Generate synthetic/model stage trajectory for display sync
    t_dummy = np.arange(0, 3600, 30)
    stages = np.random.choice([0, 1, 2, 3, 4], size=len(t_dummy), p=[0.2, 0.2, 0.4, 0.1, 0.1])
    
    stage_names = {0: 'Wake', 1: 'N1', 2: 'N2', 3: 'N3', 4: 'REM'}
    stage_text = [stage_names[s] for s in stages]
    
    fig.add_trace(go.Scatter(
        x=t_dummy, y=stages, mode='lines+markers',
        line=dict(color=ACCENT_BLUE, width=2, shape='hv'),
        name='Hypnogram Stage',
        text=stage_text
    ))
    
    fig.update_layout(
        paper_bgcolor=CARD_BG, plot_bgcolor='#0E1015',
        margin=dict(l=60, r=30, t=25, b=30),
        xaxis=dict(title="Time (seconds)", gridcolor='#1F2430', range=[0, 3600]),
        yaxis=dict(
            tickvals=[0, 1, 2, 3, 4],
            ticktext=['Wake', 'N1', 'N2', 'N3', 'REM'],
            gridcolor='#1F2430',
            autorange="reversed"
        ),
        font=dict(color=TEXT_COLOR)
    )
    return fig

# Add Annotation Callback
@app.callback(
    [Output('annotations-store', 'data'),
     Output('annotation-table-container', 'children')],
    [Input('add-annot-btn', 'n_clicks')],
    [State('annot-type-dropdown', 'value'),
     State('annot-onset-input', 'value'),
     State('annot-duration-input', 'value'),
     State('annotations-store', 'data')]
)
def add_annotation(n_clicks, a_type, onset, duration, current_annots):
    if n_clicks > 0 and onset is not None:
        new_annot = {
            'onset': onset,
            'duration': duration if duration else 1.0,
            'description': a_type
        }
        current_annots.append(new_annot)

    if not current_annots:
        table_children = html.P("No annotations added yet for this session.", style={'fontSize': '12px', 'color': '#8A99AD', 'fontStyle': 'italic'})
    else:
        df_annots = pd.DataFrame(current_annots)
        table_children = dash_table.DataTable(
            data=df_annots.to_dict('records'),
            columns=[{'name': i.title(), 'id': i} for i in df_annots.columns],
            style_header={'backgroundColor': '#1F2430', 'color': '#FFF', 'fontWeight': 'bold'},
            style_cell={'backgroundColor': CARD_BG, 'color': TEXT_COLOR, 'fontSize': '12px', 'textAlign': 'left'}
        )

    return current_annots, table_children

if __name__ == '__main__':
    app.run(debug=True, port=8050)
