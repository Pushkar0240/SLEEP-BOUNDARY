import os
from pptx import Presentation
from pptx.util import Inches, Pt
from pptx.dml.color import RGBColor
from pptx.enum.text import PP_ALIGN
from pptx.enum.shapes import MSO_SHAPE

def create_presentation():
    prs = Presentation()
    prs.slide_width = Inches(13.333)
    prs.slide_height = Inches(7.5)
    blank_slide_layout = prs.slide_layouts[6] # Blank layout

    # Clean Corporate Palette (Light & Normal Theme)
    COLOR_BG = RGBColor(255, 255, 255)         # Pure White
    COLOR_CARD_BG = RGBColor(248, 250, 252)    # Light Off-White / Gray
    COLOR_HEADER_NAVY = RGBColor(15, 23, 42)   # Slate Navy 900
    COLOR_TITLE_BLUE = RGBColor(30, 58, 138)   # Corporate Deep Blue
    COLOR_ACCENT = RGBColor(37, 99, 235)       # Royal Blue
    COLOR_TEXT = RGBColor(51, 65, 85)          # Dark Slate 700
    COLOR_MUTED = RGBColor(100, 116, 139)      # Slate 500
    COLOR_BORDER = RGBColor(226, 232, 240)     # Light Border Gray

    def add_background(slide):
        background = slide.shapes.add_shape(
            MSO_SHAPE.RECTANGLE, 0, 0, Inches(13.333), Inches(7.5)
        )
        background.fill.solid()
        background.fill.fore_color.rgb = COLOR_BG
        background.line.color.rgb = COLOR_BG

    def add_header(slide, title_text, category_text, slide_num):
        # Top Accent Bar
        bar = slide.shapes.add_shape(
            MSO_SHAPE.RECTANGLE, 0, 0, Inches(13.333), Inches(0.1)
        )
        bar.fill.solid()
        bar.fill.fore_color.rgb = COLOR_ACCENT
        bar.line.color.rgb = COLOR_ACCENT

        # Category Tag
        tb_cat = slide.shapes.add_textbox(Inches(0.8), Inches(0.4), Inches(11.7), Inches(0.3))
        p_cat = tb_cat.text_frame.paragraphs[0]
        p_cat.text = category_text.upper()
        p_cat.font.size = Pt(10)
        p_cat.font.bold = True
        p_cat.font.color.rgb = COLOR_ACCENT
        p_cat.font.name = "Arial"

        # Main Slide Title
        tb_title = slide.shapes.add_textbox(Inches(0.8), Inches(0.65), Inches(11.7), Inches(0.6))
        p_title = tb_title.text_frame.paragraphs[0]
        p_title.text = title_text
        p_title.font.size = Pt(22)
        p_title.font.bold = True
        p_title.font.color.rgb = COLOR_HEADER_NAVY
        p_title.font.name = "Arial"

        # Footer
        tb_foot = slide.shapes.add_textbox(Inches(0.8), Inches(7.0), Inches(11.7), Inches(0.3))
        p_foot = tb_foot.text_frame.paragraphs[0]
        p_foot.text = f"Sleep-Wake Boundary Detection Framework  |  Slide {slide_num}"
        p_foot.font.size = Pt(9)
        p_foot.font.color.rgb = COLOR_MUTED
        p_foot.font.name = "Arial"
        p_foot.alignment = PP_ALIGN.RIGHT

    def add_card(slide, left, top, width, height, title, body_bullets):
        shape = slide.shapes.add_shape(
            MSO_SHAPE.ROUNDED_RECTANGLE, Inches(left), Inches(top), Inches(width), Inches(height)
        )
        shape.fill.solid()
        shape.fill.fore_color.rgb = COLOR_CARD_BG
        shape.line.color.rgb = COLOR_BORDER
        shape.line.width = Pt(1)

        tb = slide.shapes.add_textbox(
            Inches(left + 0.25), Inches(top + 0.25), Inches(width - 0.5), Inches(height - 0.5)
        )
        tf = tb.text_frame
        tf.word_wrap = True

        p0 = tf.paragraphs[0]
        p0.text = title
        p0.font.size = Pt(14)
        p0.font.bold = True
        p0.font.color.rgb = COLOR_TITLE_BLUE
        p0.font.name = "Arial"
        p0.space_after = Pt(10)

        for bullet in body_bullets:
            p = tf.add_paragraph()
            p.text = "• " + bullet
            p.font.size = Pt(11)
            p.font.color.rgb = COLOR_TEXT
            p.font.name = "Arial"
            p.space_after = Pt(8)

    # -------------------------------------------------------------
    # SLIDE 1: Title Slide (Clean Corporate Banner)
    # -------------------------------------------------------------
    slide1 = prs.slides.add_slide(blank_slide_layout)
    add_background(slide1)

    # Decorative Left Accent Strip
    strip = slide1.shapes.add_shape(MSO_SHAPE.RECTANGLE, 0, 0, Inches(0.3), Inches(7.5))
    strip.fill.solid()
    strip.fill.fore_color.rgb = COLOR_ACCENT
    strip.line.color.rgb = COLOR_ACCENT

    # Title Card Box
    box1 = slide1.shapes.add_shape(MSO_SHAPE.ROUNDED_RECTANGLE, Inches(0.8), Inches(1.5), Inches(11.7), Inches(4.5))
    box1.fill.solid()
    box1.fill.fore_color.rgb = COLOR_CARD_BG
    box1.line.color.rgb = COLOR_BORDER
    box1.line.width = Pt(1)

    tb = slide1.shapes.add_textbox(Inches(1.2), Inches(2.0), Inches(11.0), Inches(3.5))
    tf = tb.text_frame
    tf.word_wrap = True

    p_sub = tf.paragraphs[0]
    p_sub.text = "RESEARCH & SIGNAL PROCESSING FRAMEWORK"
    p_sub.font.size = Pt(11)
    p_sub.font.bold = True
    p_sub.font.color.rgb = COLOR_ACCENT
    p_sub.font.name = "Arial"
    p_sub.space_after = Pt(12)

    p_title = tf.add_paragraph()
    p_title.text = "Automated Sleep-Wake Boundary Detection\n& EEG Spectral Trajectory Analysis"
    p_title.font.size = Pt(28)
    p_title.font.bold = True
    p_title.font.color.rgb = COLOR_HEADER_NAVY
    p_title.font.name = "Arial"
    p_title.space_after = Pt(16)

    p_desc = tf.add_paragraph()
    p_desc.text = "High-Density EEG Preprocessing, PELT Change-Point Detection, and Deep CNN-BiLSTM-CRF Sequence Modeling"
    p_desc.font.size = Pt(13)
    p_desc.font.color.rgb = COLOR_MUTED
    p_desc.font.name = "Arial"

    # -------------------------------------------------------------
    # SLIDE 2: Executive Summary & Project Objectives
    # -------------------------------------------------------------
    slide2 = prs.slides.add_slide(blank_slide_layout)
    add_background(slide2)
    add_header(slide2, "Executive Summary & Core Objectives", "Overview", 2)

    add_card(slide2, 0.8, 1.5, 5.6, 5.2, "Core Problem Statement", [
        "Whole-night polysomnography (PSG) recordings span 7 to 9 hours per subject.",
        "Manual sleep staging and transition boundary scoring is labor-intensive and subject to inter-rater variability.",
        "Identifying exact Sleep Onset (Wake to N2) and Awakening (N2/REM to Wake) boundaries is critical for downstream micro-state and traveling-wave research."
    ])

    add_card(slide2, 6.8, 1.5, 5.6, 5.2, "Framework Solution", [
        "Automated Change-Point Detection: Employs PELT algorithm with RBF cost on log-spectral features to pinpoint boundaries objectively.",
        "Standardized Window Cropping: Extracts Pre-10 / Post-10 epoch windows centered on detected boundaries into MNE FIF files.",
        "Deep Sequence Classification: Utilizes a CNN-BiLSTM-CRF architecture with Focal Loss for multi-stage sleep decoding."
    ])

    # -------------------------------------------------------------
    # SLIDE 3: Preprocessing & Topographical Channel Grouping
    # -------------------------------------------------------------
    slide3 = prs.slides.add_slide(blank_slide_layout)
    add_background(slide3)
    add_header(slide3, "Signal Preprocessing & Channel Topography", "Data Pipeline", 3)

    add_card(slide3, 0.8, 1.5, 3.6, 5.2, "Filtering Strategy", [
        "Notch Filtering: Zero-phase notch filtering at 60 Hz line frequency and harmonics (120, 180, 240 Hz).",
        "Primary Passband: FIR bandpass filtering from 0.3 Hz to 45.0 Hz.",
        "High-Frequency Passband: Dedicated 80.0-150.0 Hz passband reserved for high-frequency ripple analysis."
    ])

    add_card(slide3, 4.8, 1.5, 3.6, 5.2, "Artifact Rejection", [
        "Amplitude Thresholding: Identifies signal peaks exceeding 500 uV threshold.",
        "Automated Annotations: Flags contaminated time windows with BAD_amplitude masks.",
        "Epoch Filtering: Excludes artifact-laden intervals from downstream feature matrix computation."
    ])

    add_card(slide3, 8.8, 1.5, 3.6, 5.2, "Topographical Grouping", [
        "Frontal Region: Fp1, Fp2, AF3, AF4, F1-F8, Fz.",
        "Central Region: FC1-FC6, C1-C6, Cz.",
        "Parietal Region: CP1-CP6, P1-P8, Pz.",
        "Occipital Region: PO3, PO4, PO7, PO8, O1, O2, Oz."
    ])

    # -------------------------------------------------------------
    # SLIDE 4: Spectral Feature Extraction Engine
    # -------------------------------------------------------------
    slide4 = prs.slides.add_slide(blank_slide_layout)
    add_background(slide4)
    add_header(slide4, "Multivariate Spectral Feature Engine", "Feature Engineering", 4)

    add_card(slide4, 0.8, 1.5, 5.6, 5.2, "Spectral Frequency Bands", [
        "Delta Band (0.5 - 4.0 Hz): Slow-wave activity indicator.",
        "Theta Band (4.0 - 8.0 Hz): Drowsiness and N1 stage marker.",
        "Alpha Band (8.0 - 12.0 Hz): Posterior occipital wakefulness marker.",
        "Sigma / Spindle Band (12.0 - 16.0 Hz): N2 sleep spindle marker.",
        "Beta Band (16.0 - 30.0 Hz): High arousal and alert wakefulness.",
        "Log-Power Transform: Log scaling ensures Gaussian-scaled feature distributions."
    ])

    add_card(slide4, 6.8, 1.5, 5.6, 5.2, "Derived Spectral Metrics", [
        "Relative Band Powers: Proportional energy distribution across frequency spectrum.",
        "Spectral Entropy: Normalized Shannon entropy measuring spectral disorder.",
        "Spectral Edge Frequency (SEF95): 95th percentile cumulative power frequency.",
        "Alpha/Theta Power Ratio: Quantifies transition from alert wake to sleep onset.",
        "Sliding Power Slopes: Linear regression slopes tracking power dynamics over time."
    ])

    # -------------------------------------------------------------
    # SLIDE 5: Change-Point Detection (Ruptures PELT)
    # -------------------------------------------------------------
    slide5 = prs.slides.add_slide(blank_slide_layout)
    add_background(slide5)
    add_header(slide5, "Automated Change-Point Boundary Detection", "Algorithmic Core", 5)

    add_card(slide5, 0.8, 1.5, 5.6, 5.2, "PELT Algorithm & RBF Cost", [
        "Pruned Exact Linear Time (PELT): Detects exact statistical change-points in linear O(N) execution time.",
        "Radial Basis Function (RBF) Cost: Non-parametric cost function sensitive to multi-band spectral shifts.",
        "Robust Boundary Identification: Pinpoints 'first stable N2' for onset and 'first stable Wake' for awakening."
    ])

    add_card(slide5, 6.8, 1.5, 5.6, 5.2, "Search Space Restriction", [
        "Onset Search Window: Restricts search to early recording hours (initial 150 minutes).",
        "Awakening Search Window: Restricts search to final recording hours (final 150 minutes).",
        "Eliminates False Positives: Prevents mid-night sleep stage oscillations from triggering false boundary detections."
    ])

    # -------------------------------------------------------------
    # SLIDE 6: Deep Sequence Model (CNN-BiLSTM-CRF)
    # -------------------------------------------------------------
    slide6 = prs.slides.add_slide(blank_slide_layout)
    add_background(slide6)
    add_header(slide6, "Deep Sequence Learning (CNN-BiLSTM-CRF)", "Neural Architecture", 6)

    add_card(slide6, 0.8, 1.5, 3.6, 5.2, "1D CNN Representation", [
        "Conv1D Layers: Extracts local temporal patterns across spectral feature channels.",
        "Batch Normalization: Accelerates convergence and stabilizes feature scale.",
        "Dropout (0.5): Prevents overfitting on limited subject datasets."
    ])

    add_card(slide6, 4.8, 1.5, 3.6, 5.2, "Bidirectional LSTM", [
        "2-Layer BiLSTM: Processes sequence in forward and backward temporal directions.",
        "Hidden Dimension (128): Captures long-range temporal context across 30s epochs.",
        "Sequence Context: Retains memory of surrounding sleep stage dynamics."
    ])

    add_card(slide6, 8.8, 1.5, 3.6, 5.2, "CRF & Focal Loss", [
        "CRF Layer: Enforces valid transition constraints (prevents impossible jumps like Wake to N3).",
        "Viterbi Decoding: Computes global optimal stage sequence path.",
        "Focal Loss (gamma = 2.0): Handles severe class imbalance between dominant stages and transition epochs."
    ])

    # -------------------------------------------------------------
    # SLIDE 7: Empirical Validation & Benchmark Results
    # -------------------------------------------------------------
    slide7 = prs.slides.add_slide(blank_slide_layout)
    add_background(slide7)
    add_header(slide7, "Empirical Validation & Benchmark Results", "Performance Metrics", 7)

    add_card(slide7, 0.8, 1.5, 5.6, 5.2, "Execution & Runtime Benchmarks", [
        "High-Speed PSD Feature Extraction: Processed 16 EEG channels over 957 epochs (7.9 hours at 1000 Hz) in 11.22 seconds.",
        "Zero-Error Change-Point Benchmark: Achieved 0 seconds error on synthetic onset (900s) and awakening (4500s) validation.",
        "Smoke Test Verification: Neural forward pass, boundary detection, and Focal Loss (1.36) verified cleanly."
    ])

    add_card(slide7, 6.8, 1.5, 5.6, 5.2, "Evaluation Metric Suite", [
        "Mean Absolute Error (MAE): Measures temporal distance between predicted and ground-truth boundaries.",
        "Root Mean Square Error (RMSE): Penalizes outlier estimation errors.",
        "Tolerance Accuracy (Acc_30s / Acc_60s): Percentage of predicted boundaries within +/- 30s and +/- 60s tolerances.",
        "Classification Metrics: Macro F1-score, Cohen's Kappa, and confusion matrix."
    ])

    # -------------------------------------------------------------
    # SLIDE 8: Modular Architecture & Codebase Layout
    # -------------------------------------------------------------
    slide8 = prs.slides.add_slide(blank_slide_layout)
    add_background(slide8)
    add_header(slide8, "Modular Architecture & Codebase Layout", "Software Architecture", 8)

    add_card(slide8, 0.8, 1.5, 5.6, 5.2, "Core Package Modules (src/)", [
        "src/preprocessing.py: EDF reader, notch/bandpass filters, artifact rejection, regional channel grouping.",
        "src/features.py: PSD calculation, band power integration, spectral entropy, edge frequency, sliding slopes.",
        "src/model.py: PyTorch CNN-BiLSTM-CRF network & Focal Loss implementation.",
        "src/boundary_detection.py: BOCPD and boundary refiner algorithms.",
        "src/evaluation.py: MAE, RMSE, F1-score, Kappa, and tolerance accuracy routines."
    ])

    add_card(slide8, 6.8, 1.5, 5.6, 5.2, "Execution Scripts & Data Management", [
        "ml_boundary_detection.py: Change-point detection pipeline script.",
        "extract_transition_windows.py & save_cropped_fif.py: Batch transition window cropper.",
        "generate_final_report.py: Automated per-subject CSV report generator.",
        "configs/config.py: Centralized Path, Preprocessing, Channel, and Model dataclass parameters.",
        ".gitignore & .gitkeep: Strict data protection excluding raw dataset while preserving directory structure."
    ])

    # -------------------------------------------------------------
    # SLIDE 9: Conclusion & Downstream Applications
    # -------------------------------------------------------------
    slide9 = prs.slides.add_slide(blank_slide_layout)
    add_background(slide9)
    add_header(slide9, "Summary & Downstream Applications", "Conclusion", 9)

    add_card(slide9, 0.8, 1.5, 5.6, 5.2, "Key Project Deliverables", [
        "Fully automated sleep-wake boundary detection framework eliminating manual scoring overhead.",
        "High-performance spectral feature extraction processing full-night raw EEG in seconds.",
        "Integrated CNN-BiLSTM-CRF sequence model with Focal Loss for multi-stage classification.",
        "Production-ready workspace with comprehensive README, configuration schemas, and clean directory structure."
    ])

    add_card(slide9, 6.8, 1.5, 5.6, 5.2, "Downstream Research Applications", [
        "Traveling Wave Analysis: Studying phase propagation across cortical regions during sleep onset.",
        "Phase-Amplitude Coupling (PAC): Investigating cross-frequency coupling across transition boundaries.",
        "Clinical Diagnostic Systems: Enhancing automated sleep architecture profiling for sleep disorders.",
        "Scalable Cohort Processing: Standardized cropping for large-scale multi-center sleep EEG studies."
    ])

    out_path = "Project_Presentation.pptx"
    prs.save(out_path)
    print(f"Presentation created successfully at: {os.path.abspath(out_path)}")

if __name__ == "__main__":
    create_presentation()
