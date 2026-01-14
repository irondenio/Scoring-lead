# streamlit_app.py
# ------------------------------------------------------------
# Scoring automatique des leads (MVP)
# - Upload Excel/CSV
# - Scoring ML (LogisticRegression) si colonne cible "achat" disponible
# - Sinon scoring par règles (fallback)
# - Priorisation + recommandations
# - Export Excel
# ------------------------------------------------------------

import io
import joblib
import numpy as np
import pandas as pd
import streamlit as st

from sklearn.compose import ColumnTransformer
from sklearn.impute import SimpleImputer
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import roc_auc_score, accuracy_score
from sklearn.model_selection import train_test_split
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import OneHotEncoder

st.image("images/copyrights.png", caption="© 2026 ", width=100)
# -------------------------
# App config
# -------------------------
st.set_page_config(page_title="Scoring automatique des leads", layout="wide")
st.title("Scoring automatique des leads")
st.caption("MVP - Modèle ML + Règles")

st.subheader("Auteur : Anthony DJOUMBISI")



# -------------------------
# Helpers
# -------------------------
REQUIRED_COLUMNS = [
    "lead_id",
    "date_creation",
    "source",
    "secteur",
    "taille_entreprise",
    "fonction_contact",
    "pays",
    "ville",
    "budget_estime",
    "interactions",
    "derniere_interaction",
    "produit_interesse",
    "statut",
]

TARGET_COL = "achat"  # 1 = gagné, 0 = non gagné


def _safe_parse_dates(df: pd.DataFrame) -> pd.DataFrame:
    """Parse date columns if present; keep errors as NaT."""
    for col in ["date_creation", "derniere_interaction"]:
        if col in df.columns:
            df[col] = pd.to_datetime(df[col], errors="coerce")
    return df


def add_features(df: pd.DataFrame) -> pd.DataFrame:
    """Feature engineering minimal & robust."""
    df = df.copy()
    df = _safe_parse_dates(df)

    # Recency feature
    if "derniere_interaction" in df.columns:
        ref_date = df["derniere_interaction"].max()
        if pd.isna(ref_date):
            ref_date = pd.Timestamp.today()
        df["recence_jours"] = (ref_date - df["derniere_interaction"]).dt.days
    else:
        df["recence_jours"] = np.nan

    # Ensure numeric
    for col in ["budget_estime", "interactions", "recence_jours"]:
        if col in df.columns:
            df[col] = pd.to_numeric(df[col], errors="coerce")

    return df


def build_pipeline(X: pd.DataFrame) -> Pipeline:
    """Build preprocessing + model pipeline."""
    numeric_features = [c for c in ["budget_estime", "interactions", "recence_jours"] if c in X.columns]
    categorical_features = [c for c in [
        "source", "secteur", "taille_entreprise", "fonction_contact", "pays", "ville", "produit_interesse", "statut"
    ] if c in X.columns]

    numeric_transformer = Pipeline(steps=[
        ("imputer", SimpleImputer(strategy="median")),
    ])

    categorical_transformer = Pipeline(steps=[
        ("imputer", SimpleImputer(strategy="most_frequent")),
        ("onehot", OneHotEncoder(handle_unknown="ignore")),
    ])

    preprocessor = ColumnTransformer(
        transformers=[
            ("num", numeric_transformer, numeric_features),
            ("cat", categorical_transformer, categorical_features),
        ],
        remainder="drop"
    )

    model = LogisticRegression(
        max_iter=1000,
        class_weight="balanced",
        n_jobs=None,
        random_state=42
    )

    clf = Pipeline(steps=[("preprocessor", preprocessor), ("model", model)])
    return clf


def ml_score(df: pd.DataFrame) -> tuple[pd.DataFrame, dict]:
    """Train if TARGET_COL available; score all leads."""
    df_feat = add_features(df)

    # Basic validation
    if TARGET_COL not in df_feat.columns:
        raise ValueError("Colonne cible 'achat' absente.")

    # Drop rows where target is missing for training
    train_df = df_feat.dropna(subset=[TARGET_COL]).copy()
    if train_df.shape[0] < 50:
        raise ValueError("Historique insuffisant: au moins 50 lignes avec 'achat' (0/1) recommandé.")

    y = train_df[TARGET_COL].astype(int)
    X = train_df.drop(columns=[TARGET_COL])

    # Keep only relevant columns (robust if user has extra cols)
    keep_cols = [c for c in X.columns if c in REQUIRED_COLUMNS + ["recence_jours"]]
    X = X[keep_cols]

    X_train, X_test, y_train, y_test = train_test_split(
        X, y, test_size=0.25, random_state=42, stratify=y
    )

    pipe = build_pipeline(X_train)
    pipe.fit(X_train, y_train)

    # Evaluate
    proba_test = pipe.predict_proba(X_test)[:, 1]
    auc = roc_auc_score(y_test, proba_test)
    acc = accuracy_score(y_test, (proba_test >= 0.5).astype(int))

    # Score all rows (including those without target)
    full_X = df_feat.drop(columns=[TARGET_COL], errors="ignore")
    full_X = full_X[[c for c in full_X.columns if c in keep_cols]]
    proba_all = pipe.predict_proba(full_X)[:, 1]

    out = df_feat.copy()
    out["score_proba"] = np.round(proba_all * 100, 2)

    metrics = {
        "mode": "ML (LogisticRegression)",
        "auc": float(auc),
        "accuracy": float(acc),
        "train_rows": int(train_df.shape[0]),
    }

    # Save model in session for export/use
    #st.session_state["trained_model"] = pipe
    #return out, metrics

@st.cache_resource
def load_model():
    return joblib.load("modele_scoring_leads.joblib")

model = load_model()



def rules_score(df: pd.DataFrame) -> tuple[pd.DataFrame, dict]:
    """Heuristic scoring when no target is available."""
    df_feat = add_features(df)
    out = df_feat.copy()

    # Scores (robust defaults)
    source_weights = {
        "Referral": 20, "LinkedIn": 15, "Google Ads": 12, "Site Web": 10,
        "Salon": 8, "Emailing": 6, "Facebook Ads": 5
    }
    size_weights = {"1-10": 2, "11-50": 6, "51-200": 10, "201-500": 13, "500+": 15}

    out["w_source"] = out["source"].map(source_weights).fillna(7)
    out["w_size"] = out["taille_entreprise"].map(size_weights).fillna(6)

    # Interactions: capped contribution
    inter = pd.to_numeric(out.get("interactions", np.nan), errors="coerce").fillna(0)
    out["w_inter"] = np.clip(inter, 0, 20)

    # Recency: recent better (0..20)
    rec = pd.to_numeric(out.get("recence_jours", np.nan), errors="coerce").fillna(999)
    out["w_rec"] = np.clip(20 - (rec / 7), 0, 20)  # weekly decay

    # Budget: 0..20
    bud = pd.to_numeric(out.get("budget_estime", np.nan), errors="coerce").fillna(0)
    out["w_budget"] = np.clip((bud / 60000), 0, 20)

    raw = out["w_source"] + out["w_size"] + out["w_inter"] + out["w_rec"] + out["w_budget"]
    out["score_proba"] = np.round(np.clip(raw, 0, 100), 2)

    out.drop(columns=["w_source", "w_size", "w_inter", "w_rec", "w_budget"], inplace=True, errors="ignore")

    metrics = {"mode": "Règles (fallback)", "note": "Ajoutez une colonne 'achat' (0/1) pour activer le modèle ML."}
    return out, metrics


def add_priority_and_actions(df: pd.DataFrame) -> pd.DataFrame:
    out = df.copy()
    score = out["score_proba"].fillna(0)

    out["priorite"] = pd.cut(
        score,
        bins=[-0.01, 40, 70, 100.01],
        labels=["C (Cold)", "B (Warm)", "A (Hot)"]
    )

    def action(p):
        if p == "A (Hot)":
            return "Appel sous 24h + proposition adaptée"
        if p == "B (Warm)":
            return "Email ciblé + relance sous 48h"
        return "Nurturing (contenu) + qualification ultérieure"

    out["recommandation_action"] = out["priorite"].astype(str).map(action)
    return out


def to_excel_bytes(df: pd.DataFrame, sheet_name: str = "Scoring") -> bytes:
    buf = io.BytesIO()
    with pd.ExcelWriter(buf, engine="openpyxl") as writer:
        df.to_excel(writer, index=False, sheet_name=sheet_name)
    return buf.getvalue()


# -------------------------
# Sidebar
# -------------------------
st.sidebar.header("Paramètres")
mode = st.sidebar.radio("Mode de scoring", ["Auto", "ML (si achat disponible)", "Règles (fallback)"], index=0)
threshold_hot = st.sidebar.slider("Seuil Hot (A)", min_value=50, max_value=95, value=70, step=1)
threshold_warm = st.sidebar.slider("Seuil Warm (B)", min_value=10, max_value=70, value=40, step=1)

st.sidebar.divider()
st.sidebar.write("Modèle")
if st.sidebar.button("Télécharger le modèle entraîné (joblib)"):
    if "trained_model" in st.session_state:
        model_bytes = joblib.dumps(st.session_state["trained_model"])
        st.sidebar.download_button(
            "Download model.joblib",
            data=model_bytes,
            file_name="modele_scoring_leads.joblib",
            mime="application/octet-stream"
        )
    else:
        st.sidebar.warning("Aucun modèle entraîné dans cette session.")

# -------------------------
# Main: Upload
# -------------------------
uploaded = st.file_uploader("Importer un fichier Excel (.xlsx) ou CSV", type=["xlsx", "csv"])

if not uploaded:
    st.info("Chargez un fichier pour calculer le scoring. Vous pouvez utiliser le template fourni avec l’application.")
    st.stop()

# Read file
try:
    if uploaded.name.lower().endswith(".csv"):
        df = pd.read_csv(uploaded)
    else:
        # By default read first sheet; user can upload template sheets too
        df = pd.read_excel(uploaded)
except Exception as e:
    st.error(f"Impossible de lire le fichier: {e}")
    st.stop()

# Validate minimal columns (soft validation: allow extras, warn missing)
missing = [c for c in REQUIRED_COLUMNS if c not in df.columns]
if missing:
    st.warning("Colonnes manquantes détectées. L'app peut fonctionner partiellement, mais la qualité du scoring peut baisser.")
    st.write("Colonnes manquantes:", missing)

df = add_features(df)

# -------------------------
# Scoring
# -------------------------
use_ml = (TARGET_COL in df.columns) and (mode != "Règles (fallback)")
use_rules = (mode == "Règles (fallback)") or (not use_ml) or (mode == "Auto" and TARGET_COL not in df.columns)

try:
    if mode == "ML (si achat disponible)" and TARGET_COL not in df.columns:
        st.warning("Mode ML forcé, mais colonne 'achat' absente. Bascule en mode règles.")
        scored, metrics = rules_score(df)
    elif use_ml and mode in ["Auto", "ML (si achat disponible)"]:
        scored, metrics = ml_score(df)
    else:
        scored, metrics = rules_score(df)
except Exception as e:
    st.warning(f"Scoring ML indisponible: {e} | Bascule en scoring par règles.")
    scored, metrics = rules_score(df)

# Apply thresholds chosen by user
scored = scored.copy()
score = scored["score_proba"].fillna(0)
scored["priorite"] = np.where(score >= threshold_hot, "A (Hot)",
                      np.where(score >= threshold_warm, "B (Warm)", "C (Cold)"))
scored["recommandation_action"] = np.where(scored["priorite"] == "A (Hot)", "Appel sous 24h + proposition adaptée",
                                   np.where(scored["priorite"] == "B (Warm)", "Email ciblé + relance sous 48h",
                                            "Nurturing (contenu) + qualification ultérieure"))

# -------------------------
# Dashboard
# -------------------------
c1, c2, c3, c4 = st.columns(4)
c1.metric("Leads chargés", f"{len(scored):,}".replace(",", " "))
c2.metric("Score moyen", f"{scored['score_proba'].mean():.2f}%")
c3.metric("Hot (A)", int((scored["priorite"] == "A (Hot)").sum()))
c4.metric("Mode", metrics.get("mode", "N/A"))

with st.expander("Qualité modèle (si ML)", expanded=False):
    st.json(metrics)

st.subheader("Top leads à traiter")
top_n = st.slider("Nombre de leads affichés", 10, 200, 30, step=10)
st.dataframe(scored.sort_values("score_proba", ascending=False).head(top_n), use_container_width=True)

st.subheader("Analyse par canal / secteur")
colA, colB = st.columns(2)
with colA:
    pivot_source = scored.groupby("source", dropna=False)["score_proba"].mean().sort_values(ascending=False)
    st.dataframe(pivot_source.reset_index().rename(columns={"score_proba": "score_moyen"}), use_container_width=True)

with colB:
    pivot_sect = scored.groupby("secteur", dropna=False)["score_proba"].mean().sort_values(ascending=False)
    st.dataframe(pivot_sect.reset_index().rename(columns={"score_proba": "score_moyen"}), use_container_width=True)

# -------------------------
# Export
# -------------------------
st.subheader("Export")
export_cols = [c for c in REQUIRED_COLUMNS if c in scored.columns] + [
    "recence_jours", "score_proba", "priorite", "recommandation_action"
]
export_df = scored[export_cols].copy()

xlsx_bytes = to_excel_bytes(export_df, sheet_name="Leads_Scores")

st.download_button(
    label="Télécharger le fichier Excel (scoring + priorités)",
    data=xlsx_bytes,
    file_name="leads_scoring_export.xlsx",
    mime="application/vnd.openxmlformats-officedocument.spreadsheetml.sheet",
)

st.caption("Conseil: si vous ajoutez une colonne 'achat' (0/1) sur votre historique, l'app activera le scoring ML.")

st.image("images/porte drapeau SEAHORSE.png", caption="© 2026 ", width=100)