# -*- coding: utf-8 -*-
"""
Application Streamlit - Backtesting de la VaR Historique (Portefeuille Equity)
Violations, Test de Kupiec (POF), Test de Christoffersen (indépendance et
couverture conditionnelle) et classification Trafic Light (Comité de Bâle).
"""

import io
import numpy as np
import pandas as pd
import streamlit as st
from scipy.stats import chi2, binom
import plotly.graph_objects as go

# ==============================================================================
# CONFIGURATION GENERALE & THEME
# ==============================================================================
st.set_page_config(
    page_title="Backtesting VaR — Portefeuille Equity",
    page_icon="📐",
    layout="wide",
    initial_sidebar_state="expanded",
)

# --- Palette "risk desk" : bleu nuit profond + accent cuivré ---
INK = "#0B1F33"        # bleu nuit (fond des en-têtes, texte fort)
SLATE = "#3D4F66"      # texte secondaire
PAPER = "#F7F8FA"      # fond de page
CARD = "#FFFFFF"
LINE = "#E3E7ED"
GOLD = "#B8862E"       # accent cuivré (signature)
BLUE = "#2C5C8A"       # bleu moyen (séries neutres)
GREEN = "#2E7D5B"
YELLOW = "#C18A1F"
RED = "#B23A3A"

FONT = "'IBM Plex Sans', 'Segoe UI', sans-serif"
MONO = "'IBM Plex Mono', 'Courier New', monospace"

st.markdown(
    f"""
    <style>
    @import url('https://fonts.googleapis.com/css2?family=IBM+Plex+Sans:wght@400;500;600;700&family=IBM+Plex+Mono:wght@400;500&display=swap');

    html, body, [class*="css"] {{ font-family: {FONT}; }}
    .stApp {{ background-color: {PAPER}; }}

    .header-band {{
        background: linear-gradient(135deg, {INK} 0%, #142E4A 100%);
        border-radius: 14px;
        padding: 1.6rem 2rem;
        margin-bottom: 1.4rem;
        border-left: 5px solid {GOLD};
    }}
    .header-eyebrow {{
        color: {GOLD}; font-family: {MONO}; font-size: 0.78rem;
        letter-spacing: 0.12em; text-transform: uppercase; margin-bottom: 0.3rem;
    }}
    .header-title {{
        color: #FFFFFF; font-size: 1.85rem; font-weight: 700; margin: 0;
        line-height: 1.25;
    }}
    .header-sub {{
        color: #C7D2E0; font-size: 0.95rem; margin-top: 0.4rem;
    }}

    .kpi-card {{
        background-color: {CARD}; border: 1px solid {LINE}; border-radius: 12px;
        padding: 1rem 1.2rem; height: 100%;
    }}
    .kpi-label {{
        color: {SLATE}; font-size: 0.78rem; font-weight: 600;
        text-transform: uppercase; letter-spacing: 0.04em; margin-bottom: 0.3rem;
    }}
    .kpi-value {{
        color: {INK}; font-size: 1.6rem; font-weight: 700; font-family: {MONO};
        line-height: 1.1;
    }}
    .kpi-foot {{ color: {SLATE}; font-size: 0.78rem; margin-top: 0.25rem; }}

    .verdict-box {{
        border-radius: 12px; padding: 1.1rem 1.4rem; margin: 0.6rem 0 1rem 0;
        border-left: 5px solid var(--vc);
        background-color: color-mix(in srgb, var(--vc) 10%, white);
    }}
    .verdict-title {{
        font-weight: 700; font-size: 1.05rem; color: var(--vc); margin-bottom: 0.2rem;
    }}
    .verdict-text {{ color: {INK}; font-size: 0.92rem; }}

    .section-eyebrow {{
        font-family: {MONO}; font-size: 0.75rem; color: {GOLD};
        letter-spacing: 0.1em; text-transform: uppercase; margin-bottom: 0.1rem;
    }}
    .section-title {{
        font-size: 1.3rem; font-weight: 700; color: {INK}; margin-top: 0; margin-bottom: 0.8rem;
    }}

    .stTabs [data-baseweb="tab-list"] {{ gap: 4px; }}
    .stTabs [data-baseweb="tab"] {{
        background-color: {CARD}; border-radius: 8px 8px 0 0; padding: 0.55rem 1.1rem;
        border: 1px solid {LINE}; border-bottom: none; font-weight: 600; color: {SLATE};
    }}
    .stTabs [aria-selected="true"] {{ color: {INK} !important; border-bottom: 3px solid {GOLD}; }}

    div[data-testid="stMetricValue"] {{ font-family: {MONO}; }}
    </style>
    """,
    unsafe_allow_html=True,
)


def kpi_card(label: str, value: str, foot: str = ""):
    st.markdown(
        f"""
        <div class="kpi-card">
            <div class="kpi-label">{label}</div>
            <div class="kpi-value">{value}</div>
            <div class="kpi-foot">{foot}</div>
        </div>
        """,
        unsafe_allow_html=True,
    )


def verdict_box(title: str, text: str, color: str):
    st.markdown(
        f"""
        <div class="verdict-box" style="--vc:{color};">
            <div class="verdict-title">{title}</div>
            <div class="verdict-text">{text}</div>
        </div>
        """,
        unsafe_allow_html=True,
    )


def section_header(eyebrow: str, title: str):
    st.markdown(
        f'<div class="section-eyebrow">{eyebrow}</div>'
        f'<div class="section-title">{title}</div>',
        unsafe_allow_html=True,
    )


PLOT_TEMPLATE = dict(
    font=dict(family=FONT, color=INK),
    paper_bgcolor="rgba(0,0,0,0)",
    plot_bgcolor="rgba(0,0,0,0)",
    margin=dict(t=50, b=40, l=10, r=10),
)


# ==============================================================================
# FONCTIONS DE NETTOYAGE DES DONNEES
# ==============================================================================
def clean_data(df: pd.DataFrame) -> tuple[pd.DataFrame, dict]:
    """Supprime les lignes dont la date se répète, ne garde que la DERNIERE occurrence."""
    df = df.copy()
    df.columns = [str(c).strip() for c in df.columns]

    date_col_candidates = [c for c in df.columns if "date" in c.lower()]
    date_col = date_col_candidates[0] if date_col_candidates else df.columns[0]

    df[date_col] = pd.to_datetime(df[date_col], errors="coerce")
    df = df.dropna(subset=[date_col]).sort_values(date_col)

    n_before = len(df)
    df_clean = df.drop_duplicates(subset=date_col, keep="last").reset_index(drop=True)
    n_after = len(df_clean)
    df_clean = df_clean.rename(columns={date_col: "value_date"})

    stats = {
        "n_before": n_before, "n_after": n_after, "n_removed": n_before - n_after,
        "date_min": df_clean["value_date"].min(), "date_max": df_clean["value_date"].max(),
    }
    return df_clean, stats


# ==============================================================================
# VIOLATIONS
# ==============================================================================
def compute_violations(df: pd.DataFrame, pnl_col: str, var_col: str) -> pd.DataFrame:
    out = df.copy()
    out["pnl"] = out[pnl_col]
    out["var_estimee"] = -out[var_col].abs()
    out["violation"] = (out["pnl"] < out["var_estimee"]).astype(int)
    return out


# Valeurs critiques fixes du référentiel théorique (mémoire), seuil 1%
CHI2_CRIT_1DDL = 6.635   # chi2_{0.99 ; 1}  -> Kupiec, Christoffersen indépendance
CHI2_CRIT_2DDL = 9.210   # chi2_{0.99 ; 2}  -> Christoffersen couverture conditionnelle


# ==============================================================================
# TEST DE KUPIEC (POF)
# ==============================================================================
def kupiec_test(n_violations: int, n_obs: int, alpha: float,
                 decision_method: str = "pvalue", seuil_pvalue: float = 0.05) -> dict:
    x, n = n_violations, n_obs
    if n == 0:
        return {"LR": np.nan, "p_value": np.nan, "reject": None, "pi_hat": np.nan}

    pi_hat = x / n

    def log_lik(p, x, n):
        if p <= 0 or p >= 1:
            return -np.inf
        if x == 0:
            return (n - x) * np.log(1 - p)
        if x == n:
            return x * np.log(p)
        return x * np.log(p) + (n - x) * np.log(1 - p)

    ll_alpha = log_lik(alpha, x, n)
    if pi_hat in (0, 1):
        ll_pihat = log_lik(1e-12 if pi_hat == 0 else 1 - 1e-12, x, n)
    else:
        ll_pihat = log_lik(pi_hat, x, n)

    LR = max(-2 * (ll_alpha - ll_pihat), 0)
    p_value = 1 - chi2.cdf(LR, df=1)

    if decision_method == "critical":
        reject = LR > CHI2_CRIT_1DDL
    else:
        reject = p_value < seuil_pvalue

    return {"LR": LR, "p_value": p_value, "reject": reject, "pi_hat": pi_hat}


# ==============================================================================
# TEST DE CHRISTOFFERSEN
# ==============================================================================
def christoffersen_independence_test(violations: np.ndarray,
                                      decision_method: str = "pvalue", seuil_pvalue: float = 0.05) -> dict:
    v = violations.astype(int)
    n00 = n01 = n10 = n11 = 0
    for i in range(1, len(v)):
        prev, curr = v[i - 1], v[i]
        if prev == 0 and curr == 0:
            n00 += 1
        elif prev == 0 and curr == 1:
            n01 += 1
        elif prev == 1 and curr == 0:
            n10 += 1
        elif prev == 1 and curr == 1:
            n11 += 1

    n0_, n1_ = n00 + n01, n10 + n11
    pi01 = n01 / n0_ if n0_ > 0 else 0
    pi11 = n11 / n1_ if n1_ > 0 else 0
    pi = (n01 + n11) / (n0_ + n1_) if (n0_ + n1_) > 0 else 0

    def safe_log(p, exp):
        if exp == 0:
            return 0.0
        if p <= 0:
            return -np.inf if exp > 0 else 0.0
        if p >= 1:
            return 0.0 if exp > 0 else -np.inf
        return exp * np.log(p)

    ll_restricted = safe_log(pi, n01 + n11) + safe_log(1 - pi, n00 + n10)
    ll_unrestricted = (
        safe_log(pi01, n01) + safe_log(1 - pi01, n00)
        + safe_log(pi11, n11) + safe_log(1 - pi11, n10)
    )

    LR_ind = -2 * (ll_restricted - ll_unrestricted)
    LR_ind = max(LR_ind, 0) if np.isfinite(LR_ind) else np.nan
    p_value = 1 - chi2.cdf(LR_ind, df=1) if np.isfinite(LR_ind) else np.nan

    if not np.isfinite(LR_ind):
        reject = None
    elif decision_method == "critical":
        reject = LR_ind > CHI2_CRIT_1DDL
    else:
        reject = p_value < seuil_pvalue

    return {
        "LR_ind": LR_ind, "p_value": p_value, "reject": reject,
        "n00": n00, "n01": n01, "n10": n10, "n11": n11,
        "pi01": pi01, "pi11": pi11, "pi": pi,
    }


def christoffersen_joint_test(lr_pof: float, lr_ind: float,
                               decision_method: str = "pvalue", seuil_pvalue: float = 0.05) -> dict:
    if not (np.isfinite(lr_pof) and np.isfinite(lr_ind)):
        return {"LR_cc": np.nan, "p_value": np.nan, "reject": None}
    LR_cc = lr_pof + lr_ind
    p_value = 1 - chi2.cdf(LR_cc, df=2)
    if decision_method == "critical":
        reject = LR_cc > CHI2_CRIT_2DDL
    else:
        reject = p_value < seuil_pvalue
    return {"LR_cc": LR_cc, "p_value": p_value, "reject": reject}


# ==============================================================================
# TRAFIC LIGHT (BALE)
# ==============================================================================
def traffic_light_zone(n_violations: int, n_obs: int) -> dict:
    scale = n_obs / 250 if n_obs > 0 else 1
    green_max = 4 * scale
    yellow_max = 9 * scale

    if n_violations <= green_max:
        zone, color, multiplicateur = "Verte", GREEN, 3.00
        message = "Le modèle de VaR est jugé fiable. Aucune action requise."
    elif n_violations <= yellow_max:
        zone, color = "Jaune", YELLOW
        baremes = {5: 3.40, 6: 3.50, 7: 3.65, 8: 3.75, 9: 3.85}
        multiplicateur = baremes.get(int(round(n_violations)), 3.40)
        message = (
            "Zone d'incertitude : le modèle doit être surveillé de près. "
            "Le superviseur peut exiger des justifications et un facteur "
            "multiplicateur additionnel."
        )
    else:
        zone, color, multiplicateur = "Rouge", RED, 4.00
        message = (
            "Le modèle de VaR est jugé peu fiable : il sous-estime "
            "significativement le risque. Une révision du modèle est requise."
        )

    return {
        "zone": zone, "color": color, "multiplicateur": multiplicateur,
        "message": message, "green_max": green_max, "yellow_max": yellow_max,
    }


def binomial_confidence_bounds(n_obs: int, alpha: float, conf: float = 0.95) -> tuple[int, int]:
    lower = binom.ppf((1 - conf) / 2, n_obs, alpha)
    upper = binom.ppf(1 - (1 - conf) / 2, n_obs, alpha)
    return int(lower), int(upper)


# ==============================================================================
# EXIGENCES EN FONDS PROPRES (EFP) — APPROCHE MODELES INTERNES (BALE II)
# ==============================================================================
def compute_efp(df: pd.DataFrame, var_col: str, k_add: float, window: int = 60) -> pd.DataFrame:
    """
    FP_t = max( VaR_t ; (3 + k_add) * moyenne_60j(VaR) )

    - VaR_t : VaR (1 jour) du jour courant, en valeur absolue
    - moyenne_60j : moyenne mobile des VaR (1 jour, valeur absolue) sur 'window' jours
    - k_add : facteur de majoration additionnel (0 en zone Verte, jusqu'à 0,85 en
      zone Jaune, 1,00 en zone Rouge), tel que (3 + k_add) = multiplicateur Trafic Light
    """
    out = df.copy()
    var_abs = out[var_col].abs()
    out["var_abs"] = var_abs
    out["var_moy_60j"] = var_abs.rolling(window=window, min_periods=1).mean()
    out["fp"] = np.maximum(var_abs, (3 + k_add) * out["var_moy_60j"])
    return out


# ==============================================================================
# EN-TETE
# ==============================================================================
st.markdown(
    f"""
    <div class="header-band">
        <div class="header-eyebrow">Direction de la Gestion des Risques</div>
        <div class="header-title">📐 Backtesting de la VaR Historique — Portefeuille Equity</div>
        <div class="header-sub">Violations · Test de Kupiec (POF) · Test de Christoffersen · Trafic Light (Comité de Bâle)</div>
    </div>
    """,
    unsafe_allow_html=True,
)

# ==============================================================================
# BARRE LATERALE
# ==============================================================================
with st.sidebar:
    st.markdown("### ⚙️ Paramètres")
    uploaded_file = st.file_uploader(
        "Fichier de données (.xlsx, .csv)", type=["xlsx", "xls", "csv"]
    )

    st.markdown("---")
    alpha_pct = st.selectbox(
        "Seuil de significativité de la VaR (α)",
        options=[1.0, 5.0, 2.5, 10.0], index=0,
        format_func=lambda x: f"{x:.1f} %",
    )
    alpha = alpha_pct / 100

    st.markdown("---")
    decision_method_label = st.radio(
        "Règle de décision (Kupiec, Christoffersen)",
        options=[
            "Valeur critique fixe (seuil 1%, mémoire)",
            "p-value (seuil 5%)",
        ],
        index=0,
    )
    decision_method = "critical" if decision_method_label.startswith("Valeur critique") else "pvalue"
    seuil_pvalue = 0.05

    if decision_method == "critical":
        st.caption(
            "Valeurs critiques utilisées (seuil 1%) : "
            "χ²₀,₉₉;₁ = 6,635 (Kupiec, indépendance) · χ²₀,₉₉;₂ = 9,210 (couverture conditionnelle)."
        )
    else:
        st.caption("Décision basée sur la p-value de chaque test, comparée à 5%.")

    st.markdown("---")
    st.caption(
        "Une **violation** est enregistrée lorsque la perte réalisée "
        "(P&L = valeur hypothétique − valeur précédente) dépasse, en "
        "valeur absolue, la VaR estimée la veille."
    )

if uploaded_file is None:
    st.info(
        "👈 Importez votre fichier de données dans la barre latérale pour "
        "démarrer le backtesting (colonnes attendues : `value_date`, "
        "`hypothetical_value`, `previous_value`, `previous_var`)."
    )
    st.stop()

try:
    if uploaded_file.name.lower().endswith(".csv"):
        raw_df = pd.read_csv(uploaded_file)
    else:
        raw_df = pd.read_excel(uploaded_file)
except Exception as e:
    st.error(f"Erreur de lecture du fichier : {e}")
    st.stop()

df_clean, clean_stats = clean_data(raw_df)
cols_lower = {c.lower(): c for c in df_clean.columns}

if "hypothetical_value" in cols_lower and "previous_value" in cols_lower:
    df_clean["pnl_realise"] = (
        df_clean[cols_lower["hypothetical_value"]] - df_clean[cols_lower["previous_value"]]
    )
    pnl_col_default = "pnl_realise"
else:
    pnl_col_default = None

var_col_default = cols_lower.get("previous_var")

with st.sidebar:
    st.markdown("---")
    st.markdown("### 🧩 Colonnes")
    pnl_options = list(df_clean.columns)
    pnl_col = st.selectbox(
        "Colonne du P&L réalisé", options=pnl_options,
        index=pnl_options.index(pnl_col_default) if pnl_col_default in pnl_options else 0,
        help="Par défaut : hypothetical_value − previous_value.",
    )
    var_options = list(df_clean.columns)
    var_col = st.selectbox(
        "Colonne de la VaR estimée (veille)", options=var_options,
        index=var_options.index(var_col_default) if var_col_default in var_options else 0,
    )

df_bt = compute_violations(df_clean, pnl_col, var_col)
n_obs = len(df_bt)
n_viol = int(df_bt["violation"].sum())
taux_viol = n_viol / n_obs if n_obs > 0 else np.nan

kupiec_res = kupiec_test(n_viol, n_obs, alpha, decision_method=decision_method, seuil_pvalue=seuil_pvalue)
ind_res = christoffersen_independence_test(
    df_bt["violation"].values, decision_method=decision_method, seuil_pvalue=seuil_pvalue
)
joint_res = christoffersen_joint_test(
    kupiec_res["LR"], ind_res["LR_ind"], decision_method=decision_method, seuil_pvalue=seuil_pvalue
)
tl = traffic_light_zone(n_viol, n_obs)
lo, hi = binomial_confidence_bounds(n_obs, alpha)

k_add = tl["multiplicateur"] - 3.0  # majoration additionnelle (0 en zone verte)
df_efp = compute_efp(df_bt, var_col="var_estimee", k_add=k_add)
fp_dernier = df_efp["fp"].iloc[-1]
var_t_dernier = df_efp["var_abs"].iloc[-1]
var_moy60_dernier = df_efp["var_moy_60j"].iloc[-1]
composante_active = "VaR_t" if var_t_dernier >= (3 + k_add) * var_moy60_dernier else "(3 + k_add) × moyenne 60j"

# ==============================================================================
# NAVIGATION PRINCIPALE
# ==============================================================================
tab_overview, tab_violations, tab_kupiec, tab_christoffersen, tab_traffic, tab_efp, tab_report = st.tabs(
    ["🏠 Vue d'ensemble", "📉 Violations", "📊 Kupiec", "🔗 Christoffersen", "🚦 Trafic Light", "💰 EFP", "📋 Rapport"]
)

# ------------------------------------------------------------------------------
# ONGLET 0 — VUE D'ENSEMBLE
# ------------------------------------------------------------------------------
with tab_overview:
    section_header("Étape 1", "Nettoyage des données")
    c1, c2, c3, c4 = st.columns(4)
    with c1:
        kpi_card("Lignes initiales", f"{clean_stats['n_before']:,}".replace(",", " "))
    with c2:
        kpi_card("Lignes après nettoyage", f"{clean_stats['n_after']:,}".replace(",", " "))
    with c3:
        kpi_card("Doublons supprimés", f"{clean_stats['n_removed']:,}".replace(",", " "),
                  "dernière occurrence conservée")
    with c4:
        kpi_card("Période couverte",
                  f"{clean_stats['date_min'].strftime('%d/%m/%y')} → {clean_stats['date_max'].strftime('%d/%m/%y')}")

    with st.expander("Aperçu des données nettoyées"):
        st.dataframe(df_clean, use_container_width=True, height=280)
        buf = io.BytesIO()
        df_clean.to_excel(buf, index=False, engine="openpyxl")
        st.download_button(
            "⬇️ Télécharger les données nettoyées (.xlsx)", data=buf.getvalue(),
            file_name="donnees_nettoyees.xlsx",
            mime="application/vnd.openxmlformats-officedocument.spreadsheetml.sheet",
        )

    st.markdown("<br>", unsafe_allow_html=True)
    section_header("Synthèse", "Résultat global du backtesting")

    o1, o2, o3, o4 = st.columns(4)
    with o1:
        kpi_card("Violations / Observations", f"{n_viol} / {n_obs}", f"taux observé {taux_viol:.2%}")
    with o2:
        verdict_k = "Non rejetée" if not kupiec_res["reject"] else "Rejetée"
        kpi_card("Kupiec — H0", verdict_k, f"p-value {kupiec_res['p_value']:.4f}")
    with o3:
        if ind_res["reject"] is None:
            verdict_i, foot_i = "N/A", "aucune violation consécutive (n₁₁=0)"
        else:
            verdict_i = "Non rejetée" if not ind_res["reject"] else "Rejetée"
            foot_i = f"p-value {ind_res['p_value']:.4f}"
        kpi_card("Christoffersen — H0", verdict_i, foot_i)
    with o4:
        kpi_card("Zone Trafic Light", tl["zone"], f"multiplicateur {tl['multiplicateur']:.2f}")

    st.markdown("<br>", unsafe_allow_html=True)
    fig_overview = go.Figure()
    fig_overview.add_trace(go.Scatter(
        x=df_bt["value_date"], y=df_bt["pnl"], mode="lines",
        name="P&L réalisé", line=dict(color=BLUE, width=1.4),
    ))
    fig_overview.add_trace(go.Scatter(
        x=df_bt["value_date"], y=df_bt["var_estimee"], mode="lines",
        name="Seuil VaR", line=dict(color=GOLD, width=1.4, dash="dash"),
    ))
    viol_pts = df_bt[df_bt["violation"] == 1]
    fig_overview.add_trace(go.Scatter(
        x=viol_pts["value_date"], y=viol_pts["pnl"], mode="markers",
        name="Violations", marker=dict(color=RED, size=8, symbol="x"),
    ))
    fig_overview.update_layout(
        **PLOT_TEMPLATE, title="P&L réalisé vs seuil de VaR",
        xaxis_title="Date", yaxis_title="Montant (MAD)", height=380,
        legend=dict(orientation="h", yanchor="bottom", y=1.02, xanchor="right", x=1),
    )
    st.plotly_chart(fig_overview, use_container_width=True)

# ------------------------------------------------------------------------------
# ONGLET 1 — VIOLATIONS
# ------------------------------------------------------------------------------
with tab_violations:
    section_header("Étape 2", "Détection des violations de la VaR")

    c1, c2, c3, c4 = st.columns(4)
    with c1:
        kpi_card("Observations", f"{n_obs}")
    with c2:
        kpi_card("Violations", f"{n_viol}")
    with c3:
        kpi_card("Taux observé", f"{taux_viol:.2%}")
    with c4:
        kpi_card("Taux théorique (α)", f"{alpha:.2%}")

    fig = go.Figure()
    fig.add_trace(go.Scatter(
        x=df_bt["value_date"], y=df_bt["pnl"], mode="lines",
        name="P&L réalisé", line=dict(color=BLUE, width=1.5),
    ))
    fig.add_trace(go.Scatter(
        x=df_bt["value_date"], y=df_bt["var_estimee"], mode="lines",
        name="VaR estimée (seuil)", line=dict(color=GOLD, width=1.5, dash="dash"),
    ))
    fig.add_trace(go.Scatter(
        x=viol_pts["value_date"], y=viol_pts["pnl"], mode="markers",
        name="Violations", marker=dict(color=RED, size=9, symbol="x", line=dict(width=2)),
    ))
    fig.update_layout(
        **PLOT_TEMPLATE, title="P&L réalisé vs Seuil de VaR — Identification des violations",
        xaxis_title="Date", yaxis_title="Montant (MAD)", height=440,
        legend=dict(orientation="h", yanchor="bottom", y=1.02, xanchor="right", x=1),
    )
    st.plotly_chart(fig, use_container_width=True)

    st.markdown("##### Détail des violations")
    st.dataframe(
        viol_pts[["value_date", "pnl", "var_estimee"]].rename(
            columns={"value_date": "Date", "pnl": "P&L réalisé", "var_estimee": "VaR (seuil)"}
        ),
        use_container_width=True, hide_index=True,
    )

# ------------------------------------------------------------------------------
# ONGLET 2 — KUPIEC
# ------------------------------------------------------------------------------
with tab_kupiec:
    section_header("Étape 3", "Test de Kupiec (Proportion of Failures)")

    st.markdown(
        r"""
**Hypothèse nulle (H0)** : le taux de violation observé $\hat\pi$ est conforme au taux théorique $\alpha$.

$$
LR_{POF} = -2 \ln \left[
\frac{(1-\alpha)^{\,n-x} \; \alpha^{\,x}}{(1-\hat\pi)^{\,n-x} \; \hat\pi^{\,x}}
\right] \;\sim\; \chi^2(1)
\qquad \text{avec } \hat\pi = x/n
$$
"""
    )

    if decision_method == "critical":
        regle_kupiec = f"Rejet si LR_POF > {CHI2_CRIT_1DDL:.3f} (χ²₀,₉₉;₁, seuil 1%)"
    else:
        regle_kupiec = f"Rejet si p-value < {seuil_pvalue:.0%}"
    st.caption(f"Règle de décision active : {regle_kupiec}")

    k1, k2, k3, k4 = st.columns(4)
    with k1:
        kpi_card("Taux observé (π̂)", f"{kupiec_res['pi_hat']:.2%}")
    with k2:
        kpi_card("Statistique LR_POF", f"{kupiec_res['LR']:.4f}")
    with k3:
        kpi_card("p-value", f"{kupiec_res['p_value']:.4f}")
    with k4:
        kpi_card("Décision", "Rejetée" if kupiec_res["reject"] else "Non rejetée")

    if kupiec_res["reject"]:
        verdict_box(
            "❌ H0 rejetée",
            "Le modèle de VaR ne couvre pas correctement le risque : le taux de "
            "violation observé s'écarte significativement du taux théorique.",
            RED,
        )
    else:
        verdict_box(
            "✅ H0 non rejetée",
            "Le taux de violation observé est statistiquement compatible avec le "
            "taux théorique attendu.",
            GREEN,
        )

# ------------------------------------------------------------------------------
# ONGLET 3 — CHRISTOFFERSEN
# ------------------------------------------------------------------------------
with tab_christoffersen:
    section_header("Étape 4", "Test de Christoffersen")

    sub_ind, sub_cc = st.tabs(["🔗 Indépendance", "🧩 Couverture conditionnelle"])

    with sub_ind:
        st.markdown(
            r"""
**Hypothèse nulle (H0)** : les violations sont indépendantes dans le temps
(absence de regroupement / clustering), c'est-à-dire $\pi_{01} = \pi_{11}$.

$$
LR_{ind} = -2 \ln \left[
\frac{(1-\pi)^{\,n_{00}+n_{10}} \; \pi^{\,n_{01}+n_{11}}}
{(1-\pi_{01})^{\,n_{00}} \; \pi_{01}^{\,n_{01}} \; (1-\pi_{11})^{\,n_{10}} \; \pi_{11}^{\,n_{11}}}
\right] \;\sim\; \chi^2(1)
$$

où $n_{ij}$ désigne le nombre de transitions d'un état $i$ (jour précédent) vers
un état $j$ (jour courant), avec $0$ = pas de violation et $1$ = violation :

$$
\pi_{01} = \frac{n_{01}}{n_{00}+n_{01}}, \qquad
\pi_{11} = \frac{n_{11}}{n_{10}+n_{11}}, \qquad
\pi = \frac{n_{01}+n_{11}}{n_{00}+n_{01}+n_{10}+n_{11}}
$$
"""
        )

        if decision_method == "critical":
            regle_ind = f"Rejet si LR_ind > {CHI2_CRIT_1DDL:.3f} (χ²₀,₉₉;₁, seuil 1%)"
        else:
            regle_ind = f"Rejet si p-value < {seuil_pvalue:.0%}"
        st.caption(f"Règle de décision active : {regle_ind}")

        matrix_df = pd.DataFrame(
            {
                "Vers 0 (pas de violation)": [ind_res["n00"], ind_res["n10"]],
                "Vers 1 (violation)": [ind_res["n01"], ind_res["n11"]],
            },
            index=["Depuis 0 (pas de violation)", "Depuis 1 (violation)"],
        )

        cc1, cc2 = st.columns([1, 1.4])
        with cc1:
            st.markdown("**Matrice de transition**")
            st.dataframe(matrix_df, use_container_width=True)
            st.caption(
                f"π₀₁ = {ind_res['pi01']:.2%} · π₁₁ = {ind_res['pi11']:.2%} · π = {ind_res['pi']:.2%}"
            )
        with cc2:
            i1, i2, i3 = st.columns(3)
            with i1:
                kpi_card("LR_ind", f"{ind_res['LR_ind']:.4f}" if np.isfinite(ind_res["LR_ind"]) else "N/A")
            with i2:
                kpi_card("p-value", f"{ind_res['p_value']:.4f}" if np.isfinite(ind_res["p_value"]) else "N/A")
            with i3:
                kpi_card(
                    "Décision",
                    "N/A" if ind_res["reject"] is None else ("Rejetée" if ind_res["reject"] else "Non rejetée"),
                )

            st.markdown("<br>", unsafe_allow_html=True)
            if ind_res["reject"] is True:
                verdict_box("❌ H0 rejetée",
                            "Les violations présentent un effet de clustering : elles ne "
                            "sont pas indépendantes dans le temps.", RED)
            elif ind_res["reject"] is False:
                verdict_box("✅ H0 non rejetée",
                            "Les violations apparaissent indépendantes dans le temps.", GREEN)
            else:
                if ind_res["n11"] == 0 and ind_res["n01"] > 0:
                    cause = (
                        f"Sur les {n_viol} violations observées, aucune n'a été suivie "
                        f"d'une violation le lendemain (n₁₁ = 0). La probabilité de "
                        f"transition π₁₁ ne peut donc pas être estimée séparément de "
                        f"π₀₁, ce qui rend la statistique LR_ind incalculable. Ce n'est "
                        f"pas un défaut du modèle : avec un nombre de violations aussi "
                        f"faible, il est structurellement peu probable d'observer deux "
                        f"violations consécutives, même en l'absence de clustering réel. "
                        f"À l'inverse, cela suggère plutôt l'absence de regroupement "
                        f"visible des violations sur la période."
                    )
                elif n_viol == 0:
                    cause = "Aucune violation n'a été observée sur la période : il n'y a pas de transition à analyser."
                else:
                    cause = (
                        "Le nombre de violations est trop faible ou leur répartition trop "
                        "particulière pour estimer de façon fiable les probabilités de "
                        "transition entre états."
                    )
                verdict_box("ℹ️ Non concluant", cause, SLATE)

    with sub_cc:
        st.markdown(
            r"""
**Hypothèse nulle (H0)** : couverture correcte **et** indépendance simultanément
(couverture conditionnelle).

$$
LR_{cc} = LR_{POF} + LR_{ind} \;\sim\; \chi^2(2)
$$
"""
        )

        if decision_method == "critical":
            regle_cc = f"Rejet si LR_cc > {CHI2_CRIT_2DDL:.3f} (χ²₀,₉₉;₂, seuil 1%)"
        else:
            regle_cc = f"Rejet si p-value < {seuil_pvalue:.0%}"
        st.caption(f"Règle de décision active : {regle_cc}")

        j1, j2, j3 = st.columns(3)
        with j1:
            kpi_card("LR_cc", f"{joint_res['LR_cc']:.4f}" if np.isfinite(joint_res["LR_cc"]) else "N/A")
        with j2:
            kpi_card("p-value", f"{joint_res['p_value']:.4f}" if np.isfinite(joint_res["p_value"]) else "N/A")
        with j3:
            kpi_card(
                "Décision",
                "N/A" if joint_res["reject"] is None else ("Rejetée" if joint_res["reject"] else "Non rejetée"),
            )

        st.markdown("<br>", unsafe_allow_html=True)
        if joint_res["reject"] is True:
            verdict_box("❌ H0 rejetée",
                        "Le modèle échoue au test de couverture conditionnelle "
                        "(problème de couverture et/ou d'indépendance).", RED)
        elif joint_res["reject"] is False:
            verdict_box("✅ H0 non rejetée",
                        "Le modèle satisfait à la fois la couverture non conditionnelle "
                        "et l'indépendance des violations.", GREEN)
        else:
            verdict_box(
                "ℹ️ Non concluant",
                "LR_cc dépend de LR_ind (composante d'indépendance), qui n'a pas pu être "
                "calculée — voir l'explication dans l'onglet « Indépendance » ci-dessus "
                "(absence de violations consécutives, n₁₁ = 0).",
                SLATE,
            )

        st.markdown("<br>", unsafe_allow_html=True)
        st.markdown("##### Grille de diagnostic en cas de rejet")
        seuil_aff = CHI2_CRIT_1DDL if decision_method == "critical" else seuil_pvalue
        if decision_method == "critical":
            rejet_pof = kupiec_res["LR"] > CHI2_CRIT_1DDL
            rejet_ind = np.isfinite(ind_res["LR_ind"]) and ind_res["LR_ind"] > CHI2_CRIT_1DDL
        else:
            rejet_pof = kupiec_res["p_value"] < seuil_pvalue
            rejet_ind = np.isfinite(ind_res["p_value"]) and ind_res["p_value"] < seuil_pvalue

        diag_df = pd.DataFrame(
            {
                "Cas": [
                    "Rejet sur la fréquence",
                    "Rejet sur l'indépendance",
                    "Rejet global",
                ],
                "LR_POF": ["> seuil", "≤ seuil", "> seuil"],
                "LR_ind": ["≤ seuil", "> seuil", "> seuil"],
                "Diagnostic": [
                    "Le nombre total de violations est incorrect : mauvaise calibration du modèle.",
                    "Les violations présentent un regroupement temporel : problème dans la "
                    "modélisation de la dynamique de volatilité.",
                    "Le modèle est défaillant à la fois en calibration et en indépendance.",
                ],
            }
        )
        st.dataframe(diag_df, use_container_width=True, hide_index=True)

        if rejet_pof or rejet_ind:
            if rejet_pof and rejet_ind:
                cas_actif = "Rejet global"
            elif rejet_pof:
                cas_actif = "Rejet sur la fréquence"
            else:
                cas_actif = "Rejet sur l'indépendance"
            st.info(f"📍 Diagnostic actuel : **{cas_actif}**")
        elif ind_res["reject"] is None:
            st.caption(
                "Diagnostic non applicable : la composante d'indépendance n'a pas pu "
                "être calculée (voir ci-dessus)."
            )
        else:
            st.caption("Diagnostic non applicable : aucun rejet sur les deux composantes.")

# ------------------------------------------------------------------------------
# ONGLET 4 — TRAFIC LIGHT
# ------------------------------------------------------------------------------
with tab_traffic:
    section_header("Étape 5", "Classification Trafic Light (Comité de Bâle)")

    verdict_box(
        f"Zone {tl['zone']}",
        tl["message"] + f" <br><b>Facteur multiplicateur indicatif :</b> {tl['multiplicateur']:.2f}",
        tl["color"],
    )

    t1, t2, t3 = st.columns(3)
    with t1:
        kpi_card("Violations observées", f"{n_viol}")
    with t2:
        kpi_card("Seuil zone Verte (max.)", f"{tl['green_max']:.1f}", "mis à l'échelle de n_obs")
    with t3:
        kpi_card("Seuil zone Jaune (max.)", f"{tl['yellow_max']:.1f}", "mis à l'échelle de n_obs")

    zones_fig = go.Figure()
    n_max_plot = max(n_obs, 15)
    x_vals = list(range(0, int(n_max_plot) + 1))
    colors_bar = [
        GREEN if x <= tl["green_max"] else (YELLOW if x <= tl["yellow_max"] else RED)
        for x in x_vals
    ]
    zones_fig.add_trace(go.Bar(
        x=x_vals, y=[1] * len(x_vals), marker_color=colors_bar,
        hovertext=[f"{x} violations" for x in x_vals], hoverinfo="text", showlegend=False,
    ))
    zones_fig.add_vline(
        x=n_viol, line_width=3, line_dash="dash", line_color=INK,
        annotation_text=f"Observé : {n_viol}", annotation_position="top",
    )
    zones_fig.update_layout(
        **PLOT_TEMPLATE, title="Positionnement sur l'échelle Trafic Light",
        xaxis_title="Nombre de violations", yaxis=dict(visible=False), height=200,
    )
    st.plotly_chart(zones_fig, use_container_width=True)

    st.caption(
        f"Intervalle de confiance binomial à 95% sous H0 (n={n_obs}, α={alpha:.1%}) : "
        f"entre **{lo}** et **{hi}** violations attendues."
    )

# ------------------------------------------------------------------------------
# ONGLET 5 — EXIGENCES EN FONDS PROPRES (EFP)
# ------------------------------------------------------------------------------
with tab_efp:
    section_header("Étape 6", "Exigences en Fonds Propres (FP) — Approche modèles internes")

    st.markdown(
        r"""
**Approche modèles internes (Bâle II)** : l'exigence en fonds propres au titre
du risque de marché est calculée à partir de la VaR du jour, comparée à une
moyenne mobile des VaR sur 60 jours majorée du facteur réglementaire.

$$
FP_t = \max\Big(VaR_t \;;\; (3 + k_{add}) \times \overline{VaR}_{60j}\Big)
$$

avec : $VaR_t$ la VaR (1 jour, valeur absolue) du jour courant,
$\overline{VaR}_{60j}$ la moyenne mobile des VaR (1 jour) sur les 60 derniers
jours, et $k_{add}$ le facteur de majoration additionnel déterminé par la zone
Trafic Light (0 en zone Verte, jusqu'à 0,85 en zone Jaune, 1,00 en zone Rouge),
de sorte que $(3+k_{add})$ correspond au multiplicateur affiché dans l'onglet
Trafic Light.
"""
    )

    e1, e2, e3, e4 = st.columns(4)
    with e1:
        kpi_card("Facteur (3 + k_add)", f"{3 + k_add:.2f}", f"Zone {tl['zone']} · k_add = {k_add:.2f}")
    with e2:
        kpi_card("VaR_t (dernière)", f"{var_t_dernier:,.0f}".replace(",", " "), "MAD, 1 jour")
    with e3:
        kpi_card("Moyenne VaR 60j", f"{var_moy60_dernier:,.0f}".replace(",", " "), "MAD, 1 jour")
    with e4:
        kpi_card("FP (dernière date)", f"{fp_dernier:,.0f}".replace(",", " "), "MAD")

    verdict_box(
        "Composante retenue",
        f"À la dernière date, le maximum est atteint par <b>{composante_active}</b> "
        f"— c'est cette composante qui détermine l'exigence en fonds propres.",
        GOLD,
    )

    fig_efp = go.Figure()
    fig_efp.add_trace(go.Scatter(
        x=df_efp["value_date"], y=df_efp["var_abs"], mode="lines",
        name="VaR (1 jour)", line=dict(color=BLUE, width=1.3),
    ))
    fig_efp.add_trace(go.Scatter(
        x=df_efp["value_date"], y=(3 + k_add) * df_efp["var_moy_60j"], mode="lines",
        name="(3 + k_add) × moyenne VaR 60j", line=dict(color=GOLD, width=1.3, dash="dot"),
    ))
    fig_efp.add_trace(go.Scatter(
        x=df_efp["value_date"], y=df_efp["fp"], mode="lines",
        name="FP", line=dict(color=RED, width=2),
    ))
    fig_efp.update_layout(
        **PLOT_TEMPLATE, title="Évolution des exigences en fonds propres dans le temps",
        xaxis_title="Date", yaxis_title="Montant (MAD)", height=420,
        legend=dict(orientation="h", yanchor="bottom", y=1.02, xanchor="right", x=1),
    )
    st.plotly_chart(fig_efp, use_container_width=True)

    st.markdown("##### Détail des 10 dernières observations")
    st.dataframe(
        df_efp[["value_date", "var_abs", "var_moy_60j", "fp"]].tail(10).rename(
            columns={
                "value_date": "Date", "var_abs": "VaR (1j, abs.)",
                "var_moy_60j": "Moyenne VaR 60j", "fp": "FP",
            }
        ),
        use_container_width=True, hide_index=True,
    )

    st.caption(
        "Le facteur k_add provient de la classification Trafic Light (onglet "
        "précédent) et reflète la qualité du modèle de VaR sur la période de "
        "backtesting analysée."
    )

# ------------------------------------------------------------------------------
# ONGLET 6 — RAPPORT
# ------------------------------------------------------------------------------
with tab_report:
    section_header("Synthèse", "Rapport complet du backtesting")

    methode_label = (
        "Valeur critique fixe (χ², seuil 1%)" if decision_method == "critical" else "p-value (seuil 5%)"
    )

    summary_df = pd.DataFrame(
        {
            "Indicateur": [
                "Méthode de décision utilisée",
                "Nombre d'observations", "Nombre de violations", "Taux de violation observé",
                "Taux théorique (α)", "Test de Kupiec — LR_POF", "Test de Kupiec — p-value",
                "Test de Kupiec — Décision", "Christoffersen (indépendance) — LR",
                "Christoffersen (indépendance) — p-value", "Christoffersen (indépendance) — Décision",
                "Couverture conditionnelle — LR_cc", "Couverture conditionnelle — p-value",
                "Couverture conditionnelle — Décision", "Zone Trafic Light",
                "Facteur multiplicateur (3 + k_add)", "VaR_t (dernière, MAD)",
                "Moyenne VaR 60j (dernière, MAD)", "FP (dernière date, MAD)",
            ],
            "Valeur": [
                methode_label,
                n_obs, n_viol, f"{taux_viol:.2%}", f"{alpha:.2%}",
                f"{kupiec_res['LR']:.4f}", f"{kupiec_res['p_value']:.4f}",
                "Rejetée" if kupiec_res["reject"] else "Non rejetée",
                f"{ind_res['LR_ind']:.4f}" if np.isfinite(ind_res["LR_ind"]) else "N/A",
                f"{ind_res['p_value']:.4f}" if np.isfinite(ind_res["p_value"]) else "N/A",
                "Rejetée" if ind_res["reject"] else ("Non rejetée" if ind_res["reject"] is False else "N/A"),
                f"{joint_res['LR_cc']:.4f}" if np.isfinite(joint_res["LR_cc"]) else "N/A",
                f"{joint_res['p_value']:.4f}" if np.isfinite(joint_res["p_value"]) else "N/A",
                "Rejetée" if joint_res["reject"] else ("Non rejetée" if joint_res["reject"] is False else "N/A"),
                tl["zone"], f"{tl['multiplicateur']:.2f}",
                f"{var_t_dernier:,.2f}", f"{var_moy60_dernier:,.2f}", f"{fp_dernier:,.2f}",
            ],
        }
    )
    st.dataframe(summary_df, use_container_width=True, hide_index=True, height=660)

    summary_buf = io.BytesIO()
    with pd.ExcelWriter(summary_buf, engine="openpyxl") as writer:
        df_bt.to_excel(writer, sheet_name="Donnees_Backtesting", index=False)
        df_efp[["value_date", "var_abs", "var_moy_60j", "fp"]].to_excel(
            writer, sheet_name="FP", index=False
        )
        summary_df.to_excel(writer, sheet_name="Synthese", index=False)

    st.download_button(
        "⬇️ Télécharger le rapport de backtesting complet (.xlsx)",
        data=summary_buf.getvalue(), file_name="rapport_backtesting_var.xlsx",
        mime="application/vnd.openxmlformats-officedocument.spreadsheetml.sheet",
    )


st.markdown("<br>", unsafe_allow_html=True)
st.caption(
    "Application développée pour le backtesting de la VaR Historique — "
    "Tests de Kupiec, Christoffersen et classification Trafic Light (Comité de Bâle)."
)
