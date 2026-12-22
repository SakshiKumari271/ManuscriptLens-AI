"""Clean, enterprise-grade light stylesheet for ManuscriptLens AI.

Palette:
- Main background:   #F7F8FA
- Content surfaces:  #FFFFFF
- Primary navy:      #172B4D
- Secondary text:    #687386
- Hairline borders:  #E5E9F0
- Accent bronze:     #B58A52 (sparingly for active indicators & citations)
- Success:           #25836B
- Error:             #C44D4D
"""

from __future__ import annotations

CUSTOM_CSS = """
<style>
@import url('https://fonts.googleapis.com/css2?family=Inter:wght@400;500;600;700&family=Noto+Sans+Devanagari:wght@400;500;600&display=swap');

:root {
    --ml-bg: #F7F8FA;
    --ml-surface: #FFFFFF;
    --ml-surface-subtle: #F2F4F7;
    --ml-navy: #172B4D;
    --ml-navy-hover: #223A63;
    --ml-body: #243247;
    --ml-muted: #687386;
    --ml-border: #E5E9F0;
    --ml-border-strong: #CBD3DF;
    --ml-bronze: #B58A52;
    --ml-success: #25836B;
    --ml-success-bg: #EEF6F3;
    --ml-error: #C44D4D;
    --ml-error-bg: #FBEEEE;
    --ml-warning-bg: #FBF7F1;
}

/* Global canvas and typography */
html, body, [class*="css"] {
    font-family: 'Inter', 'Noto Sans Devanagari', -apple-system, BlinkMacSystemFont, sans-serif;
    color: var(--ml-body);
}

.stApp {
    background-color: var(--ml-bg);
}

.block-container {
    padding-top: 1.75rem;
    padding-bottom: 3rem;
    padding-left: 2.25rem;
    padding-right: 2.25rem;
    max-width: 1380px;
}

/* Top header chrome cleanup */
header[data-testid="stHeader"] {
    background: rgba(247, 248, 250, 0.9);
    backdrop-filter: blur(6px);
}

/* Sidebar */
[data-testid="stSidebar"] {
    background-color: var(--ml-surface);
    border-right: 1px solid var(--ml-border);
    min-width: 264px;
    max-width: 280px;
}

[data-testid="stSidebar"] > div:first-child {
    padding-top: 1.35rem;
    padding-left: 1rem;
    padding-right: 1rem;
}

.ml-brand {
    padding-bottom: 1.1rem;
    margin-bottom: 1.1rem;
    border-bottom: 1px solid var(--ml-border);
}

.ml-brand-mark {
    display: flex;
    align-items: center;
    gap: 0.55rem;
}

.ml-brand-bar {
    width: 3px;
    height: 22px;
    background-color: var(--ml-bronze);
    border-radius: 1px;
    flex-shrink: 0;
}

.ml-brand-title {
    font-size: 1.08rem;
    font-weight: 700;
    color: var(--ml-navy);
    letter-spacing: -0.02em;
    line-height: 1.2;
}

.ml-brand-subtitle {
    font-size: 0.74rem;
    color: var(--ml-muted);
    margin-top: 0.25rem;
    margin-left: 0.75rem;
    letter-spacing: 0.01em;
}

/* Sidebar nav buttons — crisp, unclipped, subtle active left bar */
.ml-nav-heading {
    font-size: 0.68rem;
    font-weight: 600;
    text-transform: uppercase;
    letter-spacing: 0.08em;
    color: var(--ml-muted);
    margin: 0.25rem 0 0.55rem 0.2rem;
}

[data-testid="stSidebar"] .stRadio > div[role="radiogroup"] {
    display: flex;
    flex-direction: column;
    gap: 0.2rem;
}

[data-testid="stSidebar"] .stRadio label {
    display: flex !important;
    align-items: center;
    width: 100%;
    padding: 0.55rem 0.75rem;
    margin: 0;
    border-radius: 6px;
    border: 1px solid transparent;
    border-left: 3px solid transparent;
    background: transparent;
    cursor: pointer;
    transition: background-color 0.14s ease, color 0.14s ease;
    white-space: nowrap;
}

[data-testid="stSidebar"] .stRadio label:hover {
    background-color: var(--ml-surface-subtle);
}

[data-testid="stSidebar"] .stRadio label p {
    font-size: 0.87rem !important;
    font-weight: 500 !important;
    color: var(--ml-body) !important;
    line-height: 1.35 !important;
    margin: 0 !important;
    white-space: nowrap;
    overflow: visible;
}

/* Hide radio dot circle for a clean SaaS nav list */
[data-testid="stSidebar"] .stRadio label > div:first-child {
    display: none;
}

/* Active nav item */
[data-testid="stSidebar"] .stRadio label:has(input:checked) {
    background-color: var(--ml-surface-subtle);
    border-left: 3px solid var(--ml-bronze);
}

[data-testid="stSidebar"] .stRadio label:has(input:checked) p {
    color: var(--ml-navy) !important;
    font-weight: 600 !important;
}

/* Sidebar system status */
.ml-status-panel {
    margin-top: 1.25rem;
    padding-top: 1rem;
    border-top: 1px solid var(--ml-border);
}

.ml-status-row {
    display: flex;
    justify-content: space-between;
    align-items: center;
    padding: 0.3rem 0.1rem;
    font-size: 0.78rem;
    line-height: 1.3;
    border-bottom: 1px solid #F1F3F6;
}

.ml-status-row:last-child {
    border-bottom: none;
}

.ml-status-key {
    color: var(--ml-muted);
    font-weight: 400;
}

.ml-status-val {
    display: inline-flex;
    align-items: center;
    gap: 0.38rem;
    color: var(--ml-navy);
    font-weight: 500;
    font-size: 0.76rem;
    white-space: nowrap;
}

.ml-dot {
    width: 6px;
    height: 6px;
    border-radius: 50%;
    display: inline-block;
    flex-shrink: 0;
}

.ml-dot-ok { background-color: var(--ml-success); }
.ml-dot-warn { background-color: var(--ml-bronze); }
.ml-dot-err { background-color: var(--ml-error); }

.ml-sidebar-meta {
    margin-top: 0.9rem;
    padding-top: 0.85rem;
    border-top: 1px solid var(--ml-border);
    font-size: 0.72rem;
    color: var(--ml-muted);
    line-height: 1.5;
}

/* Page header */
.ml-page-header {
    padding-bottom: 0.95rem;
    margin-bottom: 1.25rem;
    border-bottom: 1px solid var(--ml-border);
}

.ml-page-title {
    font-size: 1.55rem;
    font-weight: 600;
    color: var(--ml-navy);
    letter-spacing: -0.02em;
    margin: 0;
    line-height: 1.25;
}

.ml-page-subtitle {
    font-size: 0.89rem;
    color: var(--ml-muted);
    margin: 0.28rem 0 0 0;
    line-height: 1.45;
}

/* Section headers */
.ml-section-label {
    font-size: 0.72rem;
    font-weight: 600;
    text-transform: uppercase;
    letter-spacing: 0.07em;
    color: var(--ml-muted);
    margin: 0 0 0.55rem 0;
}

.ml-pane-header {
    display: flex;
    justify-content: space-between;
    align-items: baseline;
    padding: 0 0 0.45rem 0;
    margin-bottom: 0.6rem;
    border-bottom: 1px solid var(--ml-border);
}

.ml-pane-title {
    font-size: 0.86rem;
    font-weight: 600;
    color: var(--ml-navy);
}

.ml-pane-meta {
    font-size: 0.75rem;
    color: var(--ml-muted);
}

/* Subtle horizontal stats bar (flat, no heavy card grid) */
.ml-stats-bar {
    display: flex;
    flex-wrap: wrap;
    gap: 1.75rem;
    padding: 0.7rem 1rem;
    margin: 0.85rem 0 1rem 0;
    background-color: var(--ml-surface);
    border: 1px solid var(--ml-border);
    border-radius: 6px;
}

.ml-stat-item {
    display: flex;
    flex-direction: column;
    gap: 0.12rem;
}

.ml-stat-label {
    font-size: 0.68rem;
    text-transform: uppercase;
    letter-spacing: 0.06em;
    color: var(--ml-muted);
    font-weight: 500;
}

.ml-stat-value {
    font-size: 0.88rem;
    font-weight: 600;
    color: var(--ml-navy);
}

/* Empty upload area */
.ml-empty-surface {
    background-color: var(--ml-surface);
    border: 1px dashed var(--ml-border-strong);
    border-radius: 8px;
    padding: 2.2rem 1.75rem;
    text-align: center;
    margin: 0.6rem 0 1rem 0;
}

.ml-empty-title {
    font-size: 0.98rem;
    font-weight: 600;
    color: var(--ml-navy);
    margin: 0 0 0.35rem 0;
}

.ml-empty-body {
    font-size: 0.85rem;
    color: var(--ml-muted);
    margin: 0 auto;
    max-width: 540px;
    line-height: 1.5;
}

/* Clean quiet callout bar */
.ml-notice {
    background-color: var(--ml-warning-bg);
    border: 1px solid #EAE0D0;
    border-left: 3px solid var(--ml-bronze);
    border-radius: 4px;
    padding: 0.65rem 0.9rem;
    font-size: 0.82rem;
    color: #4B4337;
    line-height: 1.48;
    margin: 0 0 1rem 0;
}

.ml-notice-ok {
    background-color: var(--ml-success-bg);
    border: 1px solid #CFE3DC;
    border-left: 3px solid var(--ml-success);
    color: #1F4E42;
}

/* File uploader refinement */
[data-testid="stFileUploader"] section {
    background-color: var(--ml-surface);
    border: 1px dashed var(--ml-border-strong);
    border-radius: 8px;
    padding: 0.9rem 1.1rem;
    transition: border-color 0.15s ease;
}

[data-testid="stFileUploader"] section:hover {
    border-color: var(--ml-navy);
}

/* Retrieved Source Passages — deliberately distinct from generated answers */
.ml-source-item {
    background-color: #FAFBFD;
    border: 1px solid var(--ml-border);
    border-left: 3px solid var(--ml-bronze);
    border-radius: 4px;
    padding: 0.78rem 0.92rem;
    margin-bottom: 0.65rem;
}

.ml-source-header {
    display: flex;
    justify-content: space-between;
    align-items: center;
    margin-bottom: 0.38rem;
    font-size: 0.72rem;
}

.ml-source-id {
    font-weight: 600;
    color: var(--ml-navy);
    letter-spacing: 0.03em;
    text-transform: uppercase;
}

.ml-source-score {
    color: var(--ml-muted);
    font-variant-numeric: tabular-nums;
}

.ml-source-body {
    font-family: 'Noto Sans Devanagari', 'Inter', sans-serif;
    font-size: 0.86rem;
    line-height: 1.65;
    color: var(--ml-body);
    white-space: pre-wrap;
}

/* Answer surface */
.ml-answer-meta {
    display: flex;
    flex-wrap: wrap;
    gap: 0.75rem;
    font-size: 0.73rem;
    color: var(--ml-muted);
    margin-top: 0.5rem;
    padding-top: 0.45rem;
    border-top: 1px solid #F0F2F6;
}

/* Image frames */
[data-testid="stImage"] {
    background-color: var(--ml-surface);
    border: 1px solid var(--ml-border);
    border-radius: 6px;
    padding: 0.5rem;
}

[data-testid="stImage"] img {
    border-radius: 3px;
}

/* Expanders — subtle flat SaaS containers */
div[data-testid="stExpander"] {
    background-color: var(--ml-surface);
    border: 1px solid var(--ml-border);
    border-radius: 6px;
}

div[data-testid="stExpander"] details summary {
    padding: 0.65rem 0.9rem;
    font-size: 0.86rem;
    font-weight: 500;
    color: var(--ml-navy);
}

/* Editable Devanagari text area */
textarea {
    font-family: 'Noto Sans Devanagari', 'Inter', sans-serif !important;
    font-size: 0.9rem !important;
    line-height: 1.72 !important;
    background-color: var(--ml-surface) !important;
    color: var(--ml-body) !important;
    border: 1px solid var(--ml-border-strong) !important;
    border-radius: 6px !important;
    padding: 0.85rem !important;
}

textarea:focus {
    border-color: var(--ml-navy) !important;
    box-shadow: 0 0 0 1px var(--ml-navy) !important;
}

/* Buttons — clean, restrained, uniform sizing */
.stButton > button,
.stDownloadButton > button,
.stFormSubmitButton > button {
    border-radius: 6px;
    font-size: 0.84rem;
    font-weight: 500;
    min-height: 2.35rem;
    padding: 0.35rem 0.9rem;
    border: 1px solid var(--ml-border-strong);
    background-color: var(--ml-surface);
    color: var(--ml-navy);
    transition: background-color 0.14s ease, border-color 0.14s ease;
    box-shadow: none;
}

.stButton > button:hover,
.stDownloadButton > button:hover,
.stFormSubmitButton > button:hover {
    background-color: var(--ml-surface-subtle);
    border-color: var(--ml-navy);
    color: var(--ml-navy);
}

.stButton > button[kind="primary"],
.stFormSubmitButton > button[kind="primary"] {
    background-color: var(--ml-navy);
    border-color: var(--ml-navy);
    color: #FFFFFF;
}

.stButton > button[kind="primary"]:hover,
.stFormSubmitButton > button[kind="primary"]:hover {
    background-color: var(--ml-navy-hover);
    border-color: var(--ml-navy-hover);
    color: #FFFFFF;
}

/* Tabs */
button[data-baseweb="tab"] {
    font-size: 0.83rem;
    font-weight: 500;
    color: var(--ml-muted);
    padding: 0.45rem 0.85rem;
}

button[data-baseweb="tab"][aria-selected="true"] {
    color: var(--ml-navy);
    font-weight: 600;
}

/* Chat messages */
[data-testid="stChatMessage"] {
    background-color: var(--ml-surface);
    border: 1px solid var(--ml-border);
    border-radius: 6px;
    padding: 0.85rem 1rem;
    margin-bottom: 0.6rem;
}

[data-testid="stChatInput"] textarea {
    font-size: 0.88rem !important;
    min-height: 2.5rem !important;
}

/* Dividers */
hr {
    border-color: var(--ml-border);
    margin: 1.2rem 0;
}

/* OCR Evaluation word alignment tokens */
.ml-diff-box {
    background-color: var(--ml-surface);
    border: 1px solid var(--ml-border);
    border-radius: 6px;
    padding: 0.9rem 1rem;
    line-height: 2.05;
    font-family: 'Noto Sans Devanagari', 'Inter', sans-serif;
    font-size: 0.9rem;
}

.ml-tok {
    display: inline-block;
    padding: 0.08rem 0.34rem;
    margin: 0.08rem 0.14rem;
    border-radius: 3px;
}

.ml-tok-eq {
    color: var(--ml-body);
}

.ml-tok-sub {
    background-color: #FBF4EA;
    border-bottom: 2px solid var(--ml-bronze);
    color: #5E4320;
}

.ml-tok-ins {
    background-color: var(--ml-error-bg);
    color: var(--ml-error);
    text-decoration: underline;
}

.ml-tok-del {
    background-color: #F1F3F6;
    color: #687386;
    text-decoration: line-through;
}

/* Source passage document/page pill */
.ml-source-doc {
    font-size: 0.72rem;
    color: var(--ml-muted);
    margin-bottom: 0.35rem;
}

/* Compact status grid on System Dashboard */
.ml-dash-grid {
    display: grid;
    grid-template-columns: repeat(auto-fit, minmax(210px, 1fr));
    gap: 0.85rem;
    margin: 0.75rem 0 1.25rem 0;
}

.ml-dash-card {
    background-color: var(--ml-surface);
    border: 1px solid var(--ml-border);
    border-radius: 6px;
    padding: 0.95rem 1.05rem;
}

.ml-dash-label {
    font-size: 0.71rem;
    text-transform: uppercase;
    letter-spacing: 0.06em;
    color: var(--ml-muted);
    font-weight: 600;
}

.ml-dash-value {
    font-size: 1.35rem;
    font-weight: 600;
    color: var(--ml-navy);
    margin-top: 0.25rem;
    line-height: 1.2;
}

.ml-dash-sub {
    font-size: 0.75rem;
    color: var(--ml-muted);
    margin-top: 0.25rem;
}

/* Small captions & labels */
.stCaption, [data-testid="stCaptionContainer"] {
    color: var(--ml-muted);
    font-size: 0.78rem;
}

/* Responsive tweaks for smaller laptops */
@media (max-width: 1024px) {
    .block-container {
        padding-left: 1.25rem;
        padding-right: 1.25rem;
    }
    .ml-stats-bar {
        gap: 1.1rem;
    }
}
</style>
"""
