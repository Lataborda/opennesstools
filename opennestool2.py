
# opennesstoolv4.py
# -----------------------------------------------------------------------------
# Combina v3 (layout de preguntas) + v2 (Radar/Polar Bar y Sidebar controls)
# -----------------------------------------------------------------------------
import io
import math
from datetime import date
from pathlib import Path
from typing import Optional, List, Dict, Any
from collections import defaultdict

import numpy as np
import pandas as pd
import streamlit as st
import matplotlib.pyplot as plt
import matplotlib.patheffects as pe
from PIL import Image

# ===============================
# Page config & theme accents
# ===============================
st.set_page_config(page_title="Openness Assessment (v4)", layout="wide")
PRIMARY = "#1F4E5F"   # petroleum blue
ACCENT  = "#3BAA8F"   # aqua green
LIGHT   = "#F4F6F8"   # light gray
GREY_TXT  = "#9CA3AF"
GRID_GREY = "#E5E7EB"

APP_TITLE = "Openness Assessment (v4)"
APERTO_COLS = ["Dimension of openness","Variable","Questions","Scale_5_text","Scale_1_text"]
SURVEY2_PATH = Path("/mnt/data/Survey2.xlsx")

# ---------------- CSS básico (tarjetas y secciones, estilo v2) ----------------
st.markdown("""
<style>
:root{ --primary:#1F4E5F; --bg-card:#FFFFFF; --fg-card:#111827; --border:#E6E8EB; --muted:#6B7280; --section:#F4F6F8; }
html[data-theme="dark"]{ --primary:#9AD0DF; --bg-card:#111827; --fg-card:#E5E7EB; --border:#334155; --muted:#9CA3AF; --section:#0B1220; }
h1, h2, h3 { color: var(--primary); }
.section { background: var(--section); border-radius: 16px; padding: 1rem 1.1rem; }
.card { background: var(--bg-card); color: var(--fg-card); border:1px solid var(--border);
        border-radius:14px; padding:1rem 1.1rem; box-shadow:0 2px 10px rgba(0,0,0,0.04); margin-bottom:.8rem; }
.block-title { font-weight:700; font-size:1.05rem; color: var(--primary); margin-bottom:.35rem; }
.card-low{border-left:6px solid #D9534F;} .card-medium{border-left:6px solid #F0AD4E;} .card-high{border-left:6px solid #5CB85C;}
.aperto-anchor{font-weight:600;}
/* radios horizontales centrados; sin fila de números superior */
div[role="radiogroup"]{ display:flex !important; flex-direction:row !important; gap:1.2rem; justify-content:center; }
</style>
""", unsafe_allow_html=True)

# ===============================
# Fallback APERTO items (de v3)
# ===============================
APERTO_ITEMS_FALLBACK = [
    {'Dimension of openness': 'OPENNES IN THE COLLABORATIVE STRUCTURE', 'Variable': 'ON1',
     'Questions': "How would you define the partnership’s capacity to integrate new actors and/or to generate new connexions with other stakeholders?",
     'Scale_5_text': 'The partnership is able to connect and to integrate new actors in the collaboration.',
     'Scale_1_text': 'The partnership is concentrated around a fixed number of actors and have limited capacities to integrate new actors.'},
    {'Dimension of openness': 'OPENNES IN THE COLLABORATIVE STRUCTURE', 'Variable': 'ON2',
     'Questions': 'How would you define the diversity of stakeholders? In particular, are farmers, producers, citizens, end-users involved in the activities?',
     'Scale_5_text': 'The partnership involves diverse stakeholders, including producers and end-users. These categories are among the most important stakeholders in the network.',
     'Scale_1_text': 'The partnership involves mainly one type of stakeholder (e.g. scientists). Producers and end-users are not directly involved in the activities.'},
    {'Dimension of openness': 'OPENNES IN THE COLLABORATIVE STRUCTURE', 'Variable': 'ON3',
     'Questions': 'How would you characterize the network of stakeholders?',
     'Scale_5_text': 'The network of stakeholders is decentralized : there is no single leader, everyone has a freedom for action.',
     'Scale_1_text': 'The network of stakholders is centralized : the leader is clearly identified, and define actions.'},
    {'Dimension of openness': 'OPENNES IN THE COLLABORATIVE STRUCTURE', 'Variable': 'ON4',
     'Questions': 'How would you define the level of governance and self-organization of the collaboration?',
     'Scale_5_text': 'Self-organization.', 'Scale_1_text': 'Controlled from outside.'},
    {'Dimension of openness': 'OPENNES IN THE COLLABORATIVE STRUCTURE', 'Variable': 'ON5',
     'Questions': 'How is the governance designed?',
     'Scale_5_text': 'Governance rules and decision-making processes are clear and jointly agreed by all partners.',
     'Scale_1_text': 'Governance is unclear with no formalized rules.'},

    {'Dimension of openness': 'OPENNESS IN COMMUNICATION AND INFORMATION SHARING', 'Variable': 'OC1',
     'Questions': 'How would you define the quality and reliability of information in the partnership?',
     'Scale_5_text': 'Information is reliable, partners can validate it across sources, and it is shared transparently.',
     'Scale_1_text': 'Information is not reliable, and partners have difficulties validating it.'},
    {'Dimension of openness': 'OPENNESS IN COMMUNICATION AND INFORMATION SHARING', 'Variable': 'OC2',
     'Questions': 'How would you define the balance in information-sharing among partners?',
     'Scale_5_text': 'Information-sharing is balanced and reciprocal among partners.',
     'Scale_1_text': 'There is unbalance in information-sharing among partners.'},
    {'Dimension of openness': 'OPENNESS IN COMMUNICATION AND INFORMATION SHARING', 'Variable': 'OC3',
     'Questions': 'How would you define data and knowledge documentation and access?',
     'Scale_5_text': '5: Data are open, properly documented, and easy to find/access/reuse.',
     'Scale_1_text': '1: Data are closed, poorly documented, or hard to find/access/reuse.'},
    {'Dimension of openness': 'OPENNESS IN COMMUNICATION AND INFORMATION SHARING', 'Variable': 'OC4',
     'Questions': 'How would you define the formalization of communication rules?',
     'Scale_5_text': 'Information sharing is protected in a formal partnership agreement that is clear to all partners.',
     'Scale_1_text': 'Information sharing is protected in an informal partnership agreement that is not clear to all partners.'},

    {'Dimension of openness': 'OPEN DESIGN', 'Variable': 'OD1',
     'Questions': 'How is the design of activities and roles decided?',
     'Scale_5_text': 'The partnership jointly designs activities and allocates roles through participatory mechanisms.',
     'Scale_1_text': 'Design decided by a small core team with limited consultation.'},
    {'Dimension of openness': 'OPEN DESIGN', 'Variable': 'OD2',
     'Questions': 'At which stages of the process does collaboration effectively occur?',
     'Scale_5_text': 'Collaboration occurs across multiple stages (design, implementation, evaluation).',
     'Scale_1_text': 'Collaboration happens only at one stage.'},
    {'Dimension of openness': 'OPEN DESIGN', 'Variable': 'OD3',
     'Questions': 'How flexible/adaptable is the design?',
     'Scale_5_text': 'Design process allows iteration, feedback and adaptation.', 'Scale_1_text': 'Design process is formalized and has few flexibilities.'},

    {'Dimension of openness': 'OPEN SPACE', 'Variable': 'OSp1',
     'Questions': 'How is the collaborative space defined?',
     'Scale_5_text': 'The space is articulated across multiple sites with clear interfaces.',
     'Scale_1_text': 'The space has no boundaries and is not defined.'},

    {'Dimension of openness': 'OPEN USE', 'Variable': 'OU1',
     'Questions': 'How would you characterize the freedom to use, modify and redistribute outputs?',
     'Scale_5_text': 'Users can freely use, modify and redistribute outputs.',
     'Scale_1_text': 'The user cannot use, modify or distribute the output.'},
    {'Dimension of openness': 'OPEN USE', 'Variable': 'OU2',
     'Questions': 'How would you define licensing and protection of outputs?',
     'Scale_5_text': 'Open licensing and transparent conditions of use.',
     'Scale_1_text': 'Data is usable with restriction of use (cost, time, etc).'},
    {'Dimension of openness': 'OPEN USE', 'Variable': 'OU3',
     'Questions': 'Is there a community around outputs that shares and improves them?',
     'Scale_5_text': 'Active community exists and shares/improves outputs.',
     'Scale_1_text': 'There is no community that sponatenously share outputs.'},

    {'Dimension of openness': 'OPEN RESEARCH', 'Variable': 'OR1',
     'Questions': 'How central is “Research” in the collaboration?',
     'Scale_5_text': 'Research is one actor among others; leadership is shared/rotating.',
     'Scale_1_text': 'Research is central/leader'},
    {'Dimension of openness': 'OPEN RESEARCH', 'Variable': 'OR2',
     'Questions': 'Could the contribution of Research be replaced by other actors without significant loss?',
     'Scale_5_text': 'Contribution of research could be replaced by other actors without loss.',
     'Scale_1_text': 'Contribution of research could be replaced by other actors with difficulty.'},

    {'Dimension of openness': 'OPEN SOCIETY', 'Variable': 'OS1',
     'Questions': 'How clear is the contribution to public interest and societal value?',
     'Scale_5_text': 'Public interest is explicit and guides decisions.',
     'Scale_1_text': 'Public interest is not explicitly considered.'},
    {'Dimension of openness': 'OPEN SOCIETY', 'Variable': 'OS2',
     'Questions': 'How explicit is the strategy for dissemination and reuse (to reach the public/beneficiaries)?',
     'Scale_5_text': 'Clear dissemination strategy to reach the public/beneficiaries and enable reuse.',
     'Scale_1_text': 'The research output is unknown. There is no strategy to enable reuse of outputs.'},
    {'Dimension of openness': 'OPEN SOCIETY', 'Variable': 'OS3',
     'Questions': 'How strong is the engagement with affected communities / users?',
     'Scale_5_text': '5: Clear alignment; public value and ethics integrated; active engagement with affected communities/users.',
     'Scale_1_text': '1: Limited or no engagement with affected communities/users.'},

    {'Dimension of openness': 'OPEN MIND', 'Variable': 'OM1',
     'Questions': 'How would you characterize the openness to external ideas and feedback (trust/mindset)?',
     'Scale_5_text': 'High trust, curiosity and openness to external ideas; collaborative mindset.',
     'Scale_1_text': 'I have difficulties to value other ideas, I have difficulties on trusting.'},
    {'Dimension of openness': 'OPEN MIND', 'Variable': 'OM2',
     'Questions': 'How does the group assimilate and transform feedback?',
     'Scale_5_text': 'Feedback is solicited, integrated, and used to adapt actions.',
     'Scale_1_text': 'The group has difficulties to assimilate and transform feedback.'},
]

# ===============================
# Recomendaciones (sistema v2)
# ===============================
RECS = {
    "OPEN NETWORK": {
        "Low":   "Map missing stakeholders beyond recurrent partners; publish open onboarding (MoUs, light-weight entry rules) and rotate facilitation to avoid centralization.",
        "Medium":"Consolidate shared governance: mixed committee (university–industry–gov–community), clear decision logs, and periodic inclusion surveys.",
        "High":  "Replicate your partner-selection methodology in new territories; publish playbook and capture lessons learned per cycle."
    },
    "OPEN RESEARCH": {
        "Low":   "Run applied-research pilots with producers/extensionists before scaling; co-define success metrics and minimum documentation (protocol + data sheet).",
        "Medium":"Formalize transfer capabilities: reproducible notebooks, data dictionaries, and short briefs for non-technical audiences.",
        "High":  "Open a pipeline for spin-offs and shared IP; align with international partners and create a fund for open replication studies."
    },
    "OPEN ACCESS": {
        "Low":   "Translate technical outputs into accessible formats (how-to guides, infographics) and assign an owner for each public artifact.",
        "Medium":"Deploy an open repository with versioning and usage analytics; offer short trainings on data use and citation.",
        "High":  "Institutionalize default-open policies with exceptions and create a public observatory with regular updates."
    },
    "OPEN DESIGN": {
        "Low":   "Make early co-design sessions mandatory with key user groups; add a simple usability checklist to each iteration.",
        "Medium":"Standardize participatory protocols for pilots and validations (who, when, feedback loop, change log).",
        "High":  "Implement continuous multi-actor feedback with scheduled redesign sprints and traceability from insight → spec change."
    },
    "OPEN SOCIETY": {
        "Low":   "Activate systematic engagement with affected communities; include equity criteria in milestones and feedback capture.",
        "Medium":"Anchor participatory governance in local/regional regulation; publish roles, rights and escalation paths.",
        "High":  "Build autonomous territorial ecosystems with institutional and financial sustainability (local funds + anchor orgs)."
    },
    "OPEN MIND": {
        "Low":   "Invest in trust-building and listening spaces; run retrospectives emphasizing learning and shared responsibility.",
        "Medium":"Offer mindset workshops (lab → entrepreneurship); pair researchers with field practitioners for short rotations.",
        "High":  "Consolidate a hybrid culture science–enterprise–community with peer mentoring and recognition for boundary spanners."
    },
    "OPEN SPACE": {
        "Low":   "Enable accessible physical/virtual collaboration spaces; define minimal facilitation and inclusive access rules.",
        "Medium":"Secure shared infrastructure (labs, makerspaces) with booking transparency and governance of maintenance.",
        "High":  "Design multi-functional venues mixing innovation, cultural identity and entrepreneurship with open programming."
    },
    "OPEN COMMUNICATION": {
        "Low":   "Create basic feedback channels and a single source of truth; define information owners and validation steps.",
        "Medium":"Guarantee traceability of decisions (minutes + rationale); maintain a searchable knowledge base with versioning.",
        "High":  "Operate open dashboards with near real-time metrics; automate notifications and API access for partners."
    },
    "OPEN USE": {
        "Low":   "Define minimum shared-use licenses for methods and outputs; clarify what can be reused and by whom.",
        "Medium":"Modularize: separate patentable from open components to maximize flexibility and adoption.",
        "High":  "Promote open-source / open hardware where feasible and provide replication kits for other territories."
    }
}
FALLBACK_LOW    = "Strengthen foundational collaboration mechanisms; set minimum open standards."
FALLBACK_MEDIUM = "Standardize what already works (playbooks, templates) and extend it to more partners."
FALLBACK_HIGH   = "Protect and scale what works: codify practices, mentor new teams, and measure outcomes at larger scope."

def get_recommendation(dim: str, cls: str) -> str:
    dim = str(dim).strip()
    cls = str(cls).strip().title()
    recs_dim = RECS.get(dim, {})
    if cls in recs_dim:
        return recs_dim[cls]
    if cls == "Low": return FALLBACK_LOW
    if cls == "Medium": return FALLBACK_MEDIUM
    if cls == "High": return FALLBACK_HIGH
    return "No recommendation available."

# ===============================
# Data loading (como v3)
# ===============================
def try_load_survey2(path: Path) -> Optional[pd.DataFrame]:
    if not path.exists(): return None
    try:
        xls = pd.ExcelFile(path)
        sheet = None
        for s in xls.sheet_names:
            if "after" in s.lower() and "analysis" in s.lower():
                sheet = s; break
        df = pd.read_excel(path, sheet_name=sheet if sheet else 0)

        rename_map = {}
        for c in df.columns:
            cl = str(c).strip().lower()
            if cl.startswith("dimension"): rename_map[c] = "Dimension of openness"
            elif cl.startswith("variable"): rename_map[c] = "Variable"
            elif "question" in cl:          rename_map[c] = "Questions"
            elif "scale_5" in cl:           rename_map[c] = "Scale_5_text"
            elif "scale_1" in cl:           rename_map[c] = "Scale_1_text"
        if rename_map: df = df.rename(columns=rename_map)

        df = df[[c for c in APERTO_COLS if c in df.columns]].copy()
        df = df.dropna(how="all")
        if "Dimension of openness" in df.columns:
            df["Dimension of openness"] = df["Dimension of openness"].ffill()
        df = df.dropna(subset=["Variable","Questions","Scale_1_text","Scale_5_text"], how="any")
        return df
    except Exception:
        return None

def load_aperto_items() -> List[Dict[str, Any]]:
    df = try_load_survey2(SURVEY2_PATH)
    if df is None or df.empty: return APERTO_ITEMS_FALLBACK
    rows = df.to_dict(orient="records")
    return [{k: (str(v).strip() if pd.notna(v) else "") for k, v in r.items()} for r in rows]

# ===============================
# Utilidades de clasificación (v2)
# ===============================
def classify_openness(x: float, low_max: float, med_max: float) -> str:
    if np.isnan(x): return "N/A"
    if x < low_max: return "Low"
    elif x <= med_max: return "Medium"
    else: return "High"

def preserve_order(seq):  # mantiene el orden de aparición de dimensiones
    return list(dict.fromkeys(seq))

# ===============================
# Gráficos estilo v2 (Radar / Polar Bar)
# ===============================
def _multiline(s: str) -> str:
    return "\n".join(s.replace("_", " ").split())

def plot_polar_bar(dimensions_df, size_px=560):
    labels  = dimensions_df["Dimension"].tolist()
    values  = dimensions_df["MeanScore"].tolist()
    classes = dimensions_df["Classification"].tolist()
    N = len(labels)
    angles = np.linspace(0, 2*np.pi, N, endpoint=False)

    color_map = {"Low": "#DC6B67", "Medium": "#E6B85C", "High": "#6BBF8E", "N/A": "#9CA3AF"}
    colors = [color_map.get(c, "#6B7280") for c in classes]
    labels_ml = [_multiline(s) for s in labels]

    dpi = 120; size_in = size_px / dpi
    fig, ax = plt.subplots(figsize=(size_in, size_in), dpi=dpi, subplot_kw={'projection': 'polar'})
    fig.patch.set_facecolor("white"); ax.set_facecolor("white")

    ax.bar(np.linspace(0, 2*np.pi, 360), [3]*360, width=np.deg2rad(1), bottom=0,
           color=GREY_TXT, alpha=0.06, edgecolor=None, zorder=0)

    ax.set_ylim(0, 5.0)
    ax.yaxis.grid(color=GRID_GREY, alpha=0.45, linestyle="--")
    ax.xaxis.grid(color=GRID_GREY, alpha=0.35)
    ax.set_yticks([1,2,3,4,5]); ax.set_yticklabels(["1","2","3","4","5"], color=GREY_TXT, fontsize=9)

    width = 2*np.pi/N * 0.80
    ax.bar(angles, values, width=width, bottom=0, color=colors, alpha=0.88,
           edgecolor="white", linewidth=1.0, zorder=2)

    ax.set_xticks(angles); ax.set_xticklabels([])
    r_label = 4.70
    for ang, lab in zip(angles, labels_ml):
        ax.text(ang, r_label, lab, ha="center", va="center", fontsize=9, fontweight="bold", color=PRIMARY)

    ax.set_title("Openness Polar Bar", va='bottom', fontsize=12, fontweight='bold', color=PRIMARY, pad=6)
    fig.tight_layout(pad=0.4)
    return fig

def plot_radar(dimensions_df, size_px=560):
    values = dimensions_df["MeanScore"].to_numpy(dtype=float)
    labels = dimensions_df["Dimension"].tolist()
    N = len(labels)
    angles = np.linspace(0, 2*np.pi, N, endpoint=False)
    values_closed = np.concatenate([values, values[:1]])
    angles_closed = np.concatenate([angles, angles[:1]])

    dpi = 120; size_in = size_px / dpi
    fig = plt.figure(figsize=(size_in, size_in), dpi=dpi)
    ax = fig.add_subplot(111, projection='polar')
    fig.patch.set_facecolor("white"); ax.set_facecolor("white")

    ax.plot(angles_closed, values_closed, linewidth=2, color=PRIMARY)
    ax.fill(angles_closed, values_closed, alpha=0.12, color=PRIMARY)

    ax.set_ylim(1, 5.0)
    ax.set_yticks([1,2,3,4,5]); ax.set_yticklabels(["1","2","3","4","5"], color=GREY_TXT, fontsize=9)
    ax.yaxis.grid(color=GRID_GREY, alpha=0.45, linestyle="--"); ax.xaxis.grid(color=GRID_GREY, alpha=0.35)

    labels_ml = [_multiline(s) for s in labels]
    ax.set_xticks(angles); ax.set_xticklabels([])
    r_label = 4.70
    for ang, lab in zip(angles, labels_ml):
        ax.text(ang, r_label, lab, ha="center", va="center", fontsize=9, fontweight="bold", color=PRIMARY)

    ax.set_theta_offset(np.pi/2); ax.set_theta_direction(-1)
    ax.set_title("Openness Radar", va='bottom', fontsize=12, fontweight='bold', color=PRIMARY, pad=6)
    fig.tight_layout(pad=0.4)
    return fig

# ===============================
# Preguntas (v3) – radios horizontales sin fila de números superior
# ===============================
def render_likert_question(code: str, title: str, caption: str,
                           left_anchor: str, right_anchor: str,
                           key: Optional[str]=None) -> str:
    key = key or f"{code}_radio"

    # Título grande
    st.subheader(title)

    
    colL, colC, colR = st.columns([3,4,3], vertical_alignment="top")
    with colL:
        st.markdown(f"<div class='aperto-anchor'>{left_anchor}</div>", unsafe_allow_html=True)
    with colC:
        choice = st.radio(
            label="",
            options=["1","2","3","4","5"],
            horizontal=True,
            label_visibility="collapsed",
            key=key
        )
    with colR:
        st.markdown(f"<div class='aperto-anchor'>{right_anchor}</div>", unsafe_allow_html=True)

    st.markdown(f"**Selected:** {choice}")
    return choice


def render_aperto_block(items: List[Dict[str, Any]], block_title: Optional[str]=None) -> Dict[str, int]:
    if block_title: st.markdown(f"### {block_title}")
    scores: Dict[str, int] = {}
    for row in items:
        code = row.get("Variable","").strip()
        q = str(row.get("Questions","")).strip()
        left = str(row.get("Scale_1_text","")).strip()
        right = str(row.get("Scale_5_text","")).strip()
        title = f"{code} – {q.split('?')[0].strip()}."
        sel = render_likert_question(code, title, q, left, right, key=f"{code}_radio")
        scores[code] = int(sel) if sel and sel.isdigit() else 3
    return scores

def group_by_dimension(items: List[Dict[str, Any]]) -> Dict[str, List[Dict[str, Any]]]:
    grouped: Dict[str, List[Dict[str, Any]]] = {}
    for it in items:
        dim = it.get("Dimension of openness","").strip()
        grouped.setdefault(dim, []).append(it)
    return grouped

def compute_dimension_averages(scores: Dict[str, int], groups: Dict[str, List[Dict[str, Any]]]) -> pd.DataFrame:
    rows = []
    for dim, its in groups.items():
        vals = [scores.get(it.get("Variable","").strip()) for it in its if it.get("Variable","").strip() in scores]
        vals = [v for v in vals if v is not None]
        avg = round(sum(vals)/len(vals), 3) if vals else np.nan
        rows.append({"Dimension": dim, "Avg (1–5)": avg, "n_Variables": len(vals)})
    return pd.DataFrame(rows)

# ===============================
# Modo B (matriz 1–3) – traído de v2
# ===============================
def collect_scores_en(dim_name, questions, key_prefix):
    st.header(dim_name)
    scores = []
    for i, (question, options) in enumerate(questions):
        choice = st.radio(f"{i+1}. {question}", list(options.keys()), key=f"{key_prefix}_{i}")
        scores.append(options[choice])

    st.markdown("**How was this dimension organized structurally?**")
    struct_labels = [
        "Rules and decisions were imposed by external or hierarchical actors",
        "It was a mix between external rules and self-coordination mechanisms",
        "The structure was generated autonomously by the involved actors"
    ]
    struct_values = {struct_labels[0]: 1, struct_labels[1]: 2, struct_labels[2]: 3}
    selected_struct = st.radio("Degree of regulation vs. autonomy", struct_labels, key=f"struct_{key_prefix}")
    struct = struct_values[selected_struct]
    return scores, struct

Q_ENGAGEMENT = [
    ("How many distinct sectors actively participated in the project network?", {
        "5 or more sectors": 3, "4 sectors": 2.5, "3 sectors": 2, "2 sectors": 1.5, "1 or none": 1
    }),
    ("How many actors were actively involved in the project?", {
        "More than 5 actors": 3, "4 actors": 2.5, "3 actors": 2, "2 actors": 1.5, "1 actor or none": 1
    }),
]
Q_APPLICATION = [
    ("How accessible is the generated knowledge?", {
        "Free and unrestricted": 3, "Mostly free": 2.5, "With significant restrictions": 2,
        "Only with specific permissions": 1.5, "Closed": 1
    }),
]
Q_INFRA = [
    ("What level of trust and transparency existed among partners?", {
        "High trust and clear transparency": 3, "Generally good": 2.5, "Moderate": 2, "Low trust or opaque": 1.5, "No trust/opaque": 1
    }),
]
Q_RESEARCH = [
    ("How structured was participation in the research process?", {
        "Broad and structured": 3, "Structured but not constant": 2.5, "Moderate": 2, "Limited": 1.5, "None": 1
    }),
]

def interpret_band(x: float):
    if x >= 2.5: return "High"
    elif x >= 2.0: return "Medium"
    elif x >= 1.5: return "Low"
    else: return "Closed"

def annotate_clustered_points(ax, positions, r_points=18):
    groups = defaultdict(list)
    for name, (x, y) in positions.items():
        groups[(round(x, 3), round(y, 3))].append(name)
    for (x, y), names in groups.items():
        k = len(names)
        if k == 1:
            txt = ax.annotate(
                names[0], xy=(x, y), xytext=(10, 10), textcoords='offset points',
                arrowprops=dict(arrowstyle="-", lw=0.6, color="#6B7280"),
                fontsize=9, color=PRIMARY
            )
            txt.set_path_effects([pe.Stroke(linewidth=3, foreground="white"), pe.Normal()])
        else:
            angles = np.linspace(0, 2*np.pi, k, endpoint=False)
            for name, ang in zip(names, angles):
                dx = r_points * np.cos(ang); dy = r_points * np.sin(ang)
                txt = ax.annotate(
                    name, xy=(x, y), xytext=(dx, dy), textcoords='offset points',
                    ha='center', va='center', fontsize=9, color=PRIMARY,
                    arrowprops=dict(arrowstyle="-", lw=0.6, color="#6B7280",
                                    shrinkA=2, shrinkB=2, connectionstyle="arc3,rad=0.1")
                )
                txt.set_path_effects([pe.Stroke(linewidth=3, foreground="white"), pe.Normal()])

# ===============================
# Sidebar – Analysis mode & opciones
# ===============================
st.title("Openness Assessment")
st.caption("Mode A: Questionnaire 1–5 · Mode B: 2-Axis Matrix 1–3")
mode = st.sidebar.selectbox("Analysis mode", ["A) Questionnaire (1–5)", "B) 2-Axis Matrix (1–3)"])

# umbrales y gráficos (para Modo A)
low_max = st.sidebar.number_input("Low if mean <", min_value=1.0, max_value=5.0, value=2.5, step=0.1, key="low_A")
med_max = st.sidebar.number_input("Medium if mean ≤", min_value=1.0, max_value=5.0, value=3.5, step=0.1, key="med_A")
chart_type = st.sidebar.selectbox("Chart type", ["Polar Bar", "Radar"], key="chart_A")
chart_px   = st.sidebar.slider("Chart width (px)", 420, 900, 560, 10, key="chart_px_A")
if med_max < low_max:
    st.sidebar.warning("`Medium ≤` should be ≥ `Low <`. Adjust thresholds.")
only_low_recs = st.sidebar.checkbox(
    "Show only Low-level recommendations",
    value=True, key="only_low_recs"
)

# ===============================
# MODE A (cuestionario 1–5)
# ===============================
def render_mode_A():
    st.markdown("<div class='section'><div class='block-title'>Questionnaire (1–5)</div>", unsafe_allow_html=True)

    items = load_aperto_items()
    df_items = pd.DataFrame(items, columns=APERTO_COLS)
    dim_order = preserve_order(df_items["Dimension of openness"].tolist())
    groups = group_by_dimension(items)

    # Render preguntas
    all_scores: Dict[str, int] = {}
    for dim in dim_order:
        subset = groups.get(dim, [])
        if not subset: continue
        with st.container():
            st.markdown("---")
            block_scores = render_aperto_block(subset, block_title=dim)
            all_scores.update(block_scores)

    st.markdown("</div>", unsafe_allow_html=True)
    st.divider()

    # Resultados
    #st.header("Summary")
    dim_df = compute_dimension_averages(all_scores, groups)
    dim_df = dim_df.rename(columns={"Avg (1–5)":"MeanScore", "Dimension":"Dimension"})
    dim_df["Classification"] = dim_df["MeanScore"].apply(lambda x: classify_openness(x, low_max, med_max))

    # Tablas
    #st.dataframe(dim_df, use_container_width=True, hide_index=True)

    # Visualización
    st.subheader("Visualization")
    fig = plot_polar_bar(dim_df, size_px=chart_px) if chart_type=="Polar Bar" else plot_radar(dim_df, size_px=chart_px)
    buf = io.BytesIO(); fig.savefig(buf, format="png", dpi=120, bbox_inches="tight", pad_inches=0.15); plt.close(fig)
    st.image(buf.getvalue(), width=chart_px)
    st.download_button(f"Download {chart_type} (PNG)", buf.getvalue(),
                       f"openness_{chart_type.lower().replace(' ','_')}_{date.today()}.png",
                       "image/png", type="secondary")

    # Recomendaciones
    # --- Recommendations ---
    st.markdown("### Recommendations")
    rec_rows = []
    for _, r in dim_df.iterrows():
        dim = r["Dimension"]; cls = r["Classification"]
        rec_rows.append({
            "Dimension": dim,
            "Classification": cls,
            "Recommendation": get_recommendation(dim, cls)
        })
    rec_df = pd.DataFrame(rec_rows)

    # Orden y filtro
    order = {"Low":0, "Medium":1, "High":2, "N/A":3}
    rec_df = rec_df.sort_values(["Classification","Dimension"], key=lambda s: s.map(order))
    if only_low_recs:
        rec_df = rec_df[rec_df["Classification"] == "Low"]

    # Render de tarjetas
    for _, r in rec_df.iterrows():
        cls = r["Classification"].lower()
        card_class = "card-low" if cls=="low" else "card-medium" if cls=="medium" else "card-high"
        st.markdown(f"""
        <div class="card {card_class}">
          <div class="block-title">{r['Dimension']} — {r['Classification']}</div>
          <div>{r['Recommendation']}</div>
        </div>
        """, unsafe_allow_html=True)


# ===============================
# MODE B (matriz 1–3)
# ===============================
def render_mode_B():
    st.markdown("### 2-Axis Matrix: Level of Openness vs. Regulation/Autonomy (1–3 scale)")
    st.markdown("Rate items on a 1–3 scale (0.5 steps). X=Level of Openness (1 Low – 3 High); Y=Regulation→Autonomy (1 More Regulated – 3 More Autonomous).")

    st.divider()
    s1, y1 = collect_scores_en("1. Open Engagement", Q_ENGAGEMENT, "B_collab")
    st.divider()
    s2, y2 = collect_scores_en("2. Open Application & Adaptation", Q_APPLICATION, "B_app")
    st.divider()
    s3, y3 = collect_scores_en("3. Open Interaction Infrastructure", Q_INFRA, "B_infra")
    st.divider()
    s4, y4 = collect_scores_en("4. Open Research", Q_RESEARCH, "B_research")

    if st.button("Compute scores (Matrix)"):
        def avg(lst): return round(float(np.mean(lst)), 2) if len(lst) else np.nan
        x_scores = {"Engagement": avg(s1), "Application": avg(s2), "Interaction": avg(s3), "Research": avg(s4)}
        y_scores = {"Engagement": y1,     "Application": y2,     "Interaction": y3,     "Research": y4}
        dfB = pd.DataFrame({
            "Dimension": list(x_scores.keys()),
            "X_LevelOpenness(1-3)": [x_scores[k] for k in x_scores],
            "Y_Regulation→Autonomy(1-3)": [y_scores[k] for k in x_scores],
        })
        dfB["Band"] = dfB["X_LevelOpenness(1-3)"].apply(interpret_band)

        st.subheader("Matrix scores")
        st.dataframe(dfB, use_container_width=True, hide_index=True)

        fig, ax = plt.subplots(figsize=(7, 6))
        ax.set_facecolor("white")
        for v in [1, 2, 3]:
            ax.axvline(v, color="#E5E7EB", lw=1, zorder=0)
            ax.axhline(v, color="#E5E7EB", lw=1, zorder=0)

        dim_positions = {
            "Engagement":  (x_scores["Engagement"],  y_scores["Engagement"]),
            "Application": (x_scores["Application"], y_scores["Application"]),
            "Interaction": (x_scores["Interaction"], y_scores["Interaction"]),
            "Research":    (x_scores["Research"],    y_scores["Research"]),
        }
        for (x, y) in dim_positions.values():
            ax.scatter(x, y, color="steelblue", s=180, edgecolors="black", zorder=3)

        annotate_clustered_points(ax, dim_positions, r_points=18)

        ax.set_xlim(0.8, 3.2); ax.set_ylim(0.8, 3.2)
        ax.set_xticks([1, 2, 3]); ax.set_yticks([1, 2, 3])
        ax.set_xticklabels(["Low (1)", "Medium (2)", "High (3)"])
        ax.set_yticklabels(["More Regulated (1)", "Mixed (2)", "More Autonomous (3)"])
        ax.set_xlabel("Level of Openness"); ax.set_ylabel("Regulation vs. Autonomy")
        ax.set_title("2-Axis Matrix: Openness vs. Regulation", color=PRIMARY)
        ax.grid(True, linestyle="--", alpha=0.35, zorder=0)
        st.pyplot(fig)

# --------- Route switch ----------
if mode.startswith("A"): render_mode_A()
else: render_mode_B()
st.divider()
st.markdown('*Copyright (C) 2025. CIRAD*')
st.caption('**Authors: Alejandro Taborda A., (latabordaa@unal.edu.co), Chloé Lecombe (chloe.lecomte@cirad.fr)**')
st.image('aperto.png', width=250)
