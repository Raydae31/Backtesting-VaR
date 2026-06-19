# -*- coding: utf-8 -*-
"""
Application Streamlit - Backtesting de la VaR (Portefeuille Equity)
Calcul des violations, tests de Kupiec (POF), de Christoffersen (indépendance
et couverture conditionnelle) et classification Trafic Light (Bâle).
"""

import io
import numpy as np
import pandas as pd
import streamlit as st
from scipy.stats import chi2, binom
import plotly.graph_objects as go
import plotly.express as px

# ----------------------------------------------------------------------------
# CONFIGURATION GENERALE
# ----------------------------------------------------------------------------
st.set_page_config(
    page_title="Backtesting VaR - Portefeuille Equity",
    page_icon="📊",
    layout="wide",
)

PRIMARY = "#1F4E78"
GREEN = "#2E7D32"
YELLOW = "#F9A825"
RED = "#C62828"

st.markdown(
    f"""
    <style>
    .main-title {{
        font-size: 2rem; font-weight: 700; color: {PRIMARY};
        margin-bottom: 0rem;
    }}
    .sub-title {{
        color: #555; font-size: 1rem; margin-top: 0rem; margin-bottom: 1.5rem;
    }}
    .metric-card {{
        background-color: #F5F7FA; border-radius: 10px; padding: 1rem;
        border-left: 5px solid {PRIMARY};
    }}
    div[data-testid="stMetricValue"] {{ font-size: 1.6rem; }}
    </style>
    """,
    unsafe_allow_html=True,
)


# ----------------------------------------------------------------------------
# FONCTIONS DE NETTOYAGE DES DONNEES
# ----------------------------------------------------------------------------
def clean_data(df: pd.DataFrame) -> tuple[pd.DataFrame, dict]:
    """
    Supprime les lignes dont la date (value_date) se répète, en ne
    conservant que la DERNIERE occurrence de chaque date.
    """
    df = df.copy()
    df.columns = [str(c).strip() for c in df.columns]

    # Détection souple du nom de la colonne date
    date_col_candidates = [c for c in df.columns if "date" in c.lower()]
    date_col = date_col_candidates[0] if date_col_candidates else df.columns[0]

    df[date_col] = pd.to_datetime(df[date_col], errors="coerce", dayfirst=False)
    df = df.dropna(subset=[date_col])
    df = df.sort_values(date_col)

    n_before = len(df)
    df_clean = df.drop_duplicates(subset=date_col, keep="last").reset_index(drop=True)
    n_after = len(df_clean)

    df_clean = df_clean.rename(columns={date_col: "value_date"})

    stats = {
        "n_before": n_before,
        "n_after": n_after,
        "n_removed": n_before - n_after,
        "date_min": df_clean["value_date"].min(),
        "date_max": df_clean["value_date"].max(),
    }
    return df_clean, stats


# ----------------------------------------------------------------------------
# CALCUL DES VIOLATIONS
# ----------------------------------------------------------------------------
def compute_violations(df: pd.DataFrame, pnl_col: str, var_col: str) -> pd.DataFrame:
    """
    Une violation se produit lorsque la perte réalisée (P&L négatif)
    dépasse en valeur absolue la VaR prévue (en valeur absolue).
    Convention: var_col est négatif (perte potentielle) ou positif
    (montant de risque) -> on travaille en valeur absolue.
    """
    out = df.copy()
    out["pnl"] = out[pnl_col]
    out["var_estimee"] = -out[var_col].abs()  # perte potentielle (négative)
    out["violation"] = (out["pnl"] < out["var_estimee"]).astype(int)
    return out


# ----------------------------------------------------------------------------
# TEST DE KUPIEC (POF - Proportion of Failures)
# ----------------------------------------------------------------------------
def kupiec_test(n_violations: int, n_obs: int, alpha: float) -> dict:
    """
    H0: la proportion de violations observée = alpha (taux de couverture cible)
    LR_POF = -2 ln[ (1-alpha)^(n-x) * alpha^x / ((1-x/n)^(n-x) * (x/n)^x) ]
    suit un Chi2(1) sous H0.
    """
    x = n_violations
    n = n_obs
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
    ll_pihat = log_lik(pi_hat, x, n) if 0 < pi_hat < 1 else (
        0.0 if pi_hat in (0, 1) else -np.inf
    )

    if pi_hat in (0, 1):
        # cas limite : vraisemblance sous pi_hat = 1 (log(1)=0 pour les termes concernés)
        ll_pihat = log_lik(pi_hat if pi_hat not in (0, 1) else (1e-12 if pi_hat == 0 else 1 - 1e-12), x, n)

    LR = -2 * (ll_alpha - ll_pihat)
    LR = max(LR, 0)
    p_value = 1 - chi2.cdf(LR, df=1)
    reject = p_value < 0.05  # seuil de significativité 5% sur le test (alpha VaR à 1%)

    return {"LR": LR, "p_value": p_value, "reject": reject, "pi_hat": pi_hat}


# ----------------------------------------------------------------------------
# TEST DE CHRISTOFFERSEN (INDEPENDANCE + COUVERTURE CONDITIONNELLE)
# ----------------------------------------------------------------------------
def christoffersen_independence_test(violations: np.ndarray) -> dict:
    """
    Teste l'indépendance des violations (absence de clustering) via une
    chaîne de Markov d'ordre 1 sur la séquence binaire des violations.
    """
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

    n0_ = n00 + n01
    n1_ = n10 + n11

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
    reject = (p_value < 0.05) if np.isfinite(p_value) else None

    return {
        "LR_ind": LR_ind, "p_value": p_value, "reject": reject,
        "n00": n00, "n01": n01, "n10": n10, "n11": n11,
        "pi01": pi01, "pi11": pi11,
    }


def christoffersen_joint_test(lr_pof: float, lr_ind: float) -> dict:
    """
    Test de couverture conditionnelle (LR_cc = LR_pof + LR_ind) ~ Chi2(2)
    """
    if not (np.isfinite(lr_pof) and np.isfinite(lr_ind)):
        return {"LR_cc": np.nan, "p_value": np.nan, "reject": None}
    LR_cc = lr_pof + lr_ind
    p_value = 1 - chi2.cdf(LR_cc, df=2)
    reject = p_value < 0.05
    return {"LR_cc": LR_cc, "p_value": p_value, "reject": reject}


# ----------------------------------------------------------------------------
# TRAFIC LIGHT (BALE II/III)
# ----------------------------------------------------------------------------
def traffic_light_zone(n_violations: int, n_obs: int) -> dict:
    """
    Classification Bâle (sur 250 obs., VaR 99%) :
      - Zone VERTE  : 0 à 4 violations  -> multiplicateur 3.00 (3.00 à 3.40 selon le nb)
      - Zone JAUNE  : 5 à 9 violations  -> multiplicateur croissant 3.40 -> 3.85
      - Zone ROUGE  : 10 violations et + -> multiplicateur 4.00
    Les seuils ci-dessous sont calibrés pour n_obs=250 (référentiel Bâle) ;
    ils sont mis à l'échelle proportionnellement si n_obs diffère.
    """
    scale = n_obs / 250 if n_obs > 0 else 1
    green_max = 4 * scale
    yellow_max = 9 * scale

    if n_violations <= green_max:
        zone = "Verte"
        color = GREEN
        multiplicateur = 3.00
        message = "Le modèle de VaR est jugé fiable. Aucune action requise."
    elif n_violations <= yellow_max:
        zone = "Jaune"
        color = YELLOW
        # Barème indicatif Bâle (sur 250 obs.) pour les violations 5 à 9
        baremes = {5: 3.40, 6: 3.50, 7: 3.65, 8: 3.75, 9: 3.85}
        k = int(round(n_violations))
        multiplicateur = baremes.get(k, 3.40)
        message = (
            "Zone d'incertitude : le modèle doit être surveillé de près. "
            "Le superviseur peut exiger des justifications et un facteur "
            "multiplicateur additionnel."
        )
    else:
        zone = "Rouge"
        color = RED
        multiplicateur = 4.00
        message = (
            "Le modèle de VaR est jugé peu fiable : il sous-estime "
            "significativement le risque. Une révision du modèle est requise."
        )

    return {
        "zone": zone, "color": color, "multiplicateur": multiplicateur,
        "message": message, "green_max": green_max, "yellow_max": yellow_max,
    }


def binomial_confidence_bounds(n_obs: int, alpha: float, conf: float = 0.95) -> tuple[int, int]:
    """Bornes du nombre de violations attendu sous H0 à un niveau de confiance donné."""
    lower = binom.ppf((1 - conf) / 2, n_obs, alpha)
    upper = binom.ppf(1 - (1 - conf) / 2, n_obs, alpha)
    return int(lower), int(upper)


# ----------------------------------------------------------------------------
# INTERFACE STREAMLIT
# ----------------------------------------------------------------------------
st.markdown('<p class="main-title">📊 Backtesting de la VaR Historique</p>', unsafe_allow_html=True)
st.markdown(
    '<p class="sub-title">Portefeuille Equity — Violations, Test de Kupiec, '
    'Test de Christoffersen & Trafic Light (Bâle)</p>',
    unsafe_allow_html=True,
)

with st.sidebar:
    st.header("⚙️ Paramètres")
    uploaded_file = st.file_uploader(
        "Importer le fichier de données (.xlsx, .csv)",
        type=["xlsx", "xls", "csv"],
    )

    st.markdown("---")
    alpha_pct = st.selectbox(
        "Seuil de significativité de la VaR (α)",
        options=[1.0, 5.0, 2.5, 10.0],
        index=0,
        format_func=lambda x: f"{x:.1f} %",
    )
    alpha = alpha_pct / 100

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

# --- Lecture du fichier ---
try:
    if uploaded_file.name.lower().endswith(".csv"):
        raw_df = pd.read_csv(uploaded_file)
    else:
        raw_df = pd.read_excel(uploaded_file)
except Exception as e:
    st.error(f"Erreur de lecture du fichier : {e}")
    st.stop()

# --- Nettoyage (suppression des dates dupliquées, garde la dernière) ---
df_clean, clean_stats = clean_data(raw_df)

# --- Détection des colonnes nécessaires ---
required_guess = {
    "pnl": None,
    "var": None,
}
cols_lower = {c.lower(): c for c in df_clean.columns}

if "hypothetical_value" in cols_lower and "previous_value" in cols_lower:
    df_clean["pnl_realise"] = (
        df_clean[cols_lower["hypothetical_value"]] - df_clean[cols_lower["previous_value"]]
    )
    pnl_col = "pnl_realise"
else:
    pnl_col = None

if "previous_var" in cols_lower:
    var_col = cols_lower["previous_var"]
else:
    var_col = None

st.markdown("## 1️⃣ Nettoyage des données")
c1, c2, c3, c4 = st.columns(4)
c1.metric("Lignes initiales", clean_stats["n_before"])
c2.metric("Lignes après nettoyage", clean_stats["n_after"])
c3.metric("Doublons supprimés", clean_stats["n_removed"])
c4.metric(
    "Période",
    f"{clean_stats['date_min'].strftime('%d/%m/%Y')} → {clean_stats['date_max'].strftime('%d/%m/%Y')}",
)

with st.expander("Aperçu des données nettoyées"):
    st.dataframe(df_clean, use_container_width=True, height=300)

    buf = io.BytesIO()
    df_clean.to_excel(buf, index=False, engine="openpyxl")
    st.download_button(
        "⬇️ Télécharger les données nettoyées (.xlsx)",
        data=buf.getvalue(),
        file_name="donnees_nettoyees.xlsx",
        mime="application/vnd.openxmlformats-officedocument.spreadsheetml.sheet",
    )

# --- Sélection manuelle des colonnes si la détection automatique échoue ---
st.markdown("### Sélection des colonnes")
col_a, col_b = st.columns(2)
with col_a:
    pnl_options = list(df_clean.columns)
    default_pnl_idx = pnl_options.index(pnl_col) if pnl_col in pnl_options else 0
    pnl_col = st.selectbox(
        "Colonne du P&L réalisé",
        options=pnl_options,
        index=default_pnl_idx,
        help="Par défaut calculé comme hypothetical_value − previous_value.",
    )
with col_b:
    var_options = list(df_clean.columns)
    default_var_idx = var_options.index(var_col) if var_col in var_options else 0
    var_col = st.selectbox(
        "Colonne de la VaR estimée (veille)",
        options=var_options,
        index=default_var_idx,
    )

# ----------------------------------------------------------------------------
# CALCUL DES VIOLATIONS
# ----------------------------------------------------------------------------
df_bt = compute_violations(df_clean, pnl_col, var_col)
n_obs = len(df_bt)
n_viol = int(df_bt["violation"].sum())
taux_viol = n_viol / n_obs if n_obs > 0 else np.nan

st.markdown("## 2️⃣ Violations de la VaR")

c1, c2, c3, c4 = st.columns(4)
c1.metric("Nombre d'observations", n_obs)
c2.metric("Nombre de violations", n_viol)
c3.metric("Taux de violation observé", f"{taux_viol:.2%}")
c4.metric("Taux théorique (α)", f"{alpha:.2%}")

# --- Graphique P&L vs VaR avec violations ---
fig = go.Figure()
fig.add_trace(go.Scatter(
    x=df_bt["value_date"], y=df_bt["pnl"],
    mode="lines", name="P&L réalisé", line=dict(color=PRIMARY, width=1.5),
))
fig.add_trace(go.Scatter(
    x=df_bt["value_date"], y=df_bt["var_estimee"],
    mode="lines", name="VaR estimée (seuil)", line=dict(color=RED, width=1.5, dash="dash"),
))
viol_pts = df_bt[df_bt["violation"] == 1]
fig.add_trace(go.Scatter(
    x=viol_pts["value_date"], y=viol_pts["pnl"],
    mode="markers", name="Violations",
    marker=dict(color=RED, size=9, symbol="x"),
))
fig.update_layout(
    title="P&L réalisé vs Seuil de VaR — Identification des violations",
    xaxis_title="Date", yaxis_title="Montant (MAD)",
    legend=dict(orientation="h", yanchor="bottom", y=1.02, xanchor="right", x=1),
    height=450, margin=dict(t=60),
)
st.plotly_chart(fig, use_container_width=True)

with st.expander("Détail des violations"):
    st.dataframe(
        viol_pts[["value_date", "pnl", "var_estimee"]].rename(
            columns={"value_date": "Date", "pnl": "P&L réalisé", "var_estimee": "VaR (seuil)"}
        ),
        use_container_width=True,
    )

# ----------------------------------------------------------------------------
# TEST DE KUPIEC
# ----------------------------------------------------------------------------
st.markdown("## 3️⃣ Test de Kupiec (Proportion of Failures)")

kupiec_res = kupiec_test(n_viol, n_obs, alpha)

st.markdown(
    r"""
**Hypothèse nulle (H0)** : le taux de violation observé est conforme au taux théorique $\alpha$.

$$LR_{POF} = -2 \ln\left[\dfrac{(1-\alpha)^{n-x}\,\alpha^{x}}{(1-\hat\pi)^{n-x}\,\hat\pi^{x}}\right] \sim \chi^2(1)$$
"""
)

k1, k2, k3, k4 = st.columns(4)
k1.metric("Taux observé (π̂)", f"{kupiec_res['pi_hat']:.2%}")
k2.metric("Statistique LR_POF", f"{kupiec_res['LR']:.4f}")
k3.metric("p-value", f"{kupiec_res['p_value']:.4f}")

verdict_kupiec = "❌ Rejetée" if kupiec_res["reject"] else "✅ Non rejetée"
k4.metric("H0 (5%)", verdict_kupiec)

if kupiec_res["reject"]:
    st.error(
        "Le test de Kupiec **rejette H0** au seuil de 5% : le modèle de VaR "
        "ne couvre pas correctement le risque (le taux de violation observé "
        "s'écarte significativement du taux théorique)."
    )
else:
    st.success(
        "Le test de Kupiec **ne rejette pas H0** au seuil de 5% : le taux de "
        "violation observé est statistiquement compatible avec le taux "
        "théorique attendu."
    )

# ----------------------------------------------------------------------------
# TEST DE CHRISTOFFERSEN
# ----------------------------------------------------------------------------
st.markdown("## 4️⃣ Test de Christoffersen")

violations_arr = df_bt["violation"].values
ind_res = christoffersen_independence_test(violations_arr)
joint_res = christoffersen_joint_test(kupiec_res["LR"], ind_res["LR_ind"])

tab1, tab2 = st.tabs(["🔗 Indépendance", "🧩 Couverture conditionnelle"])

with tab1:
    st.markdown(
        r"""
**Hypothèse nulle (H0)** : les violations sont indépendantes dans le temps
(absence de regroupement / clustering).

$$LR_{ind} = -2 \ln\left[\dfrac{(1-\pi)^{n_{00}+n_{10}}\,\pi^{n_{01}+n_{11}}}
{(1-\pi_{01})^{n_{00}}\,\pi_{01}^{n_{01}}\,(1-\pi_{11})^{n_{10}}\,\pi_{11}^{n_{11}}}\right]
\sim \chi^2(1)$$
"""
    )

    matrix_df = pd.DataFrame(
        {
            "Vers 0 (pas de violation)": [ind_res["n00"], ind_res["n10"]],
            "Vers 1 (violation)": [ind_res["n01"], ind_res["n11"]],
        },
        index=["Depuis 0 (pas de violation)", "Depuis 1 (violation)"],
    )
    cc1, cc2 = st.columns([1, 1.3])
    with cc1:
        st.markdown("**Matrice de transition**")
        st.dataframe(matrix_df, use_container_width=True)
    with cc2:
        i1, i2, i3 = st.columns(3)
        i1.metric("LR_ind", f"{ind_res['LR_ind']:.4f}" if np.isfinite(ind_res["LR_ind"]) else "N/A")
        i2.metric("p-value", f"{ind_res['p_value']:.4f}" if np.isfinite(ind_res["p_value"]) else "N/A")
        verdict_ind = (
            "✅ Non rejetée" if ind_res["reject"] is False
            else ("❌ Rejetée" if ind_res["reject"] else "N/A")
        )
        i3.metric("H0 (5%)", verdict_ind)

        if ind_res["reject"] is True:
            st.error(
                "H0 **rejetée** : les violations présentent un effet de "
                "clustering (elles ne sont pas indépendantes dans le temps)."
            )
        elif ind_res["reject"] is False:
            st.success("H0 **non rejetée** : les violations apparaissent indépendantes dans le temps.")
        else:
            st.info("Test non concluant (trop peu de violations observées pour estimer la statistique).")

with tab2:
    st.markdown(
        r"""
**Hypothèse nulle (H0)** : couverture correcte ET indépendance (couverture
conditionnelle).

$$LR_{cc} = LR_{POF} + LR_{ind} \sim \chi^2(2)$$
"""
    )
    j1, j2, j3 = st.columns(3)
    j1.metric("LR_cc", f"{joint_res['LR_cc']:.4f}" if np.isfinite(joint_res["LR_cc"]) else "N/A")
    j2.metric("p-value", f"{joint_res['p_value']:.4f}" if np.isfinite(joint_res["p_value"]) else "N/A")
    verdict_cc = (
        "✅ Non rejetée" if joint_res["reject"] is False
        else ("❌ Rejetée" if joint_res["reject"] else "N/A")
    )
    j3.metric("H0 (5%)", verdict_cc)

    if joint_res["reject"] is True:
        st.error(
            "H0 **rejetée** : le modèle échoue au test de couverture "
            "conditionnelle (problème de couverture et/ou d'indépendance)."
        )
    elif joint_res["reject"] is False:
        st.success(
            "H0 **non rejetée** : le modèle satisfait à la fois la couverture "
            "non conditionnelle et l'indépendance des violations."
        )
    else:
        st.info("Test non concluant.")

# ----------------------------------------------------------------------------
# TRAFIC LIGHT (BALE)
# ----------------------------------------------------------------------------
st.markdown("## 5️⃣ Classification Trafic Light (Comité de Bâle)")

tl = traffic_light_zone(n_viol, n_obs)
lo, hi = binomial_confidence_bounds(n_obs, alpha)

st.markdown(
    f"""
    <div style="background-color:{tl['color']}20; border-left:6px solid {tl['color']};
                border-radius:8px; padding:1.2rem 1.5rem; margin-bottom:1rem;">
        <span style="font-size:1.3rem; font-weight:700; color:{tl['color']};">
            Zone {tl['zone']}
        </span><br>
        <span style="color:#333;">{tl['message']}</span><br><br>
        <b>Facteur multiplicateur indicatif :</b> {tl['multiplicateur']:.2f}
    </div>
    """,
    unsafe_allow_html=True,
)

tl1, tl2, tl3 = st.columns(3)
tl1.metric("Violations observées", n_viol)
tl2.metric(
    "Seuil zone Verte (max., mis à l'échelle)",
    f"{tl['green_max']:.1f}",
)
tl3.metric(
    "Seuil zone Jaune (max., mis à l'échelle)",
    f"{tl['yellow_max']:.1f}",
)

# --- Visuel du barème ---
zones_fig = go.Figure()
n_max_plot = max(n_obs, 15)
x_vals = list(range(0, int(n_max_plot) + 1))
colors_bar = []
for x in x_vals:
    if x <= tl["green_max"]:
        colors_bar.append(GREEN)
    elif x <= tl["yellow_max"]:
        colors_bar.append(YELLOW)
    else:
        colors_bar.append(RED)

zones_fig.add_trace(go.Bar(
    x=x_vals, y=[1] * len(x_vals), marker_color=colors_bar,
    hovertext=[f"{x} violations" for x in x_vals], hoverinfo="text",
    showlegend=False,
))
zones_fig.add_vline(
    x=n_viol, line_width=3, line_dash="dash", line_color="black",
    annotation_text=f"Observé: {n_viol}", annotation_position="top",
)
zones_fig.update_layout(
    title="Positionnement sur l'échelle Trafic Light",
    xaxis_title="Nombre de violations", yaxis=dict(visible=False),
    height=220, margin=dict(t=50, b=40),
)
st.plotly_chart(zones_fig, use_container_width=True)

st.caption(
    f"Intervalle de confiance binomial à 95% sous H0 (n={n_obs}, α={alpha:.1%}) : "
    f"entre **{lo}** et **{hi}** violations attendues."
)

# ----------------------------------------------------------------------------
# SYNTHESE GLOBALE
# ----------------------------------------------------------------------------
st.markdown("## 📋 Synthèse globale du backtesting")

summary_df = pd.DataFrame(
    {
        "Indicateur": [
            "Nombre d'observations",
            "Nombre de violations",
            "Taux de violation observé",
            "Taux théorique (α)",
            "Test de Kupiec — LR_POF",
            "Test de Kupiec — p-value",
            "Test de Kupiec — Décision (5%)",
            "Test de Christoffersen (indépendance) — LR",
            "Test de Christoffersen (indépendance) — p-value",
            "Test de Christoffersen (indépendance) — Décision (5%)",
            "Couverture conditionnelle — LR_cc",
            "Couverture conditionnelle — p-value",
            "Couverture conditionnelle — Décision (5%)",
            "Zone Trafic Light",
            "Facteur multiplicateur indicatif",
        ],
        "Valeur": [
            n_obs,
            n_viol,
            f"{taux_viol:.2%}",
            f"{alpha:.2%}",
            f"{kupiec_res['LR']:.4f}",
            f"{kupiec_res['p_value']:.4f}",
            "Rejetée" if kupiec_res["reject"] else "Non rejetée",
            f"{ind_res['LR_ind']:.4f}" if np.isfinite(ind_res["LR_ind"]) else "N/A",
            f"{ind_res['p_value']:.4f}" if np.isfinite(ind_res["p_value"]) else "N/A",
            "Rejetée" if ind_res["reject"] else ("Non rejetée" if ind_res["reject"] is False else "N/A"),
            f"{joint_res['LR_cc']:.4f}" if np.isfinite(joint_res["LR_cc"]) else "N/A",
            f"{joint_res['p_value']:.4f}" if np.isfinite(joint_res["p_value"]) else "N/A",
            "Rejetée" if joint_res["reject"] else ("Non rejetée" if joint_res["reject"] is False else "N/A"),
            tl["zone"],
            f"{tl['multiplicateur']:.2f}",
        ],
    }
)
st.dataframe(summary_df, use_container_width=True, hide_index=True)

summary_buf = io.BytesIO()
with pd.ExcelWriter(summary_buf, engine="openpyxl") as writer:
    df_bt.to_excel(writer, sheet_name="Donnees_Backtesting", index=False)
    summary_df.to_excel(writer, sheet_name="Synthese", index=False)

st.download_button(
    "⬇️ Télécharger le rapport de backtesting complet (.xlsx)",
    data=summary_buf.getvalue(),
    file_name="rapport_backtesting_var.xlsx",
    mime="application/vnd.openxmlformats-officedocument.spreadsheetml.sheet",
)

st.markdown("---")
st.caption(
    "Application développée pour le backtesting de la VaR Historique — "
    "Tests de Kupiec, Christoffersen et classification Trafic Light (Comité de Bâle)."
)
