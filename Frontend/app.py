import streamlit as st
import requests
import pandas as pd
import base64
from PIL import Image
import io
import os 

# API_URL = "http://127.0.0.1:8000"
API_URL = os.getenv("API_URL", "http://127.0.0.1:8000").rstrip("/")

# Configuration de la page Streamlit
st.set_page_config(
    page_title="CardioPredict AI | Plateforme Diagnostique",
    page_icon="🩺",
    layout="wide",
    initial_sidebar_state="expanded"
)

# ==============================================================================
# CSS PERSONNALISÉ POUR UN DESIGN MÉDICAL CLEAN & MODERNE
# ==============================================================================
st.markdown("""
<style>
    /* Styles généraux */
    .main {
        background-color: #f8f9fa;
    }
    .stAppHeader {
        background-color: rgba(255, 255, 255, 0.95);
    }
    h1, h2, h3 {
        color: #1a252f;
        font-family: 'Inter', sans-serif;
    }
    
    /* Cartes personnalisées */
    .metric-card {
        background-color: #ffffff;
        border-radius: 12px;
        padding: 20px;
        box-shadow: 0 4px 12px rgba(0,0,0,0.03);
        border: 1px solid #e9ecef;
        text-align: center;
    }
    .metric-value {
        font-size: 28px;
        font-weight: 700;
        margin-top: 5px;
    }
    .metric-label {
        font-size: 13px;
        color: #7f8c8d;
        text-transform: uppercase;
        letter-spacing: 0.5px;
    }
    
    /* Custom Badges */
    .badge-risk {
        background-color: #fde8e8;
        color: #c81e1e;
        padding: 6px 14px;
        border-radius: 20px;
        font-weight: 600;
        font-size: 14px;
        display: inline-block;
    }
    .badge-safe {
        background-color: #def7ec;
        color: #03543f;
        padding: 6px 14px;
        border-radius: 20px;
        font-weight: 600;
        font-size: 14px;
        display: inline-block;
    }
    
    /* Amélioration de la Sidebar */
    .css-1d3b13b {
        background-color: #ffffff;
    }
</style>
""", unsafe_allow_html=True)

# ==============================================================================
# BARRE LATÉRALE (SIDEBAR)
# ==============================================================================
with st.sidebar:
    st.image("https://img.icons8.com/color/96/medical-heart.png", width=64)
    st.title("CardioPredict AI")
    st.caption("Système d'Aide à la Décision Médicale")
    st.divider()
    
    st.markdown("### ⚙️ État du Service")
    try:
        health_check = requests.get(f"{API_URL}/", timeout=2)
        if health_check.status_code == 200:
            st.success("● API FastAPI en ligne")
            st.caption("Modèles `xgb_model.pkl` & `preprocessor_xgb.pkl` actifs.")
        else:
            st.warning("⚠️ Serveur API répond mais signale une erreur.")
    except Exception:
        st.error("🔴 API FastAPI hors-ligne")
        st.caption("Veuillez lancer `uvicorn main:app --reload`.")

    st.divider()
    st.info("💡 **Aide :** Importez un fichier CSV contenant les variables physiologiques de vos patients pour générer les prédictions et les analyses SHAP.")

# ==============================================================================
# CONTENU PRINCIPAL
# ==============================================================================
st.title("🩺 Évaluation du Risque Coronarien & Explicabilité SHAP")
st.markdown("Analyse prédictive automatisée basée sur le modèle **XGBoost** et explicitée cliniquement.")

st.divider()

# Zone de téléversement du fichier CSV
uploaded_file = st.file_uploader(
    "Déposez votre fichier de patients (.CSV)",
    type=["csv"],
    help="Le fichier doit contenir les constantes médicales requises (âge, tension, cholestérol, etc.)."
)

if uploaded_file is not None:
    st.write("")
    if st.button("🚀 Lancer l'Analyse Diagnostique", type="primary", use_container_width=True):
        files = {"file": (uploaded_file.name, uploaded_file.getvalue(), "text/csv")}
        
        with st.spinner("Exécution du pipeline de prédiction et génération des explications SHAP..."):
            try:
                response = requests.post(f"{API_URL}/predict/csv", files=files, timeout=60)
                if response.status_code == 200:
                    st.session_state["api_results"] = response.json()
                    st.success("Analyse terminée avec succès !")
                else:
                    st.error(f"Erreur backend : {response.json().get('detail', 'Erreur inconnue')}")
            except Exception as e:
                st.error(f"Connexion au serveur FastAPI impossible : {e}")

# Affichage des résultats si disponibles
if "api_results" in st.session_state:
    data = st.session_state["api_results"]
    results = data["results"]

    st.divider()
    
    # 1. Cartes de synthèse (Vue synthétique)
    col1, col2, col3 = st.columns(3)
    with col1:
        st.markdown(f"""
        <div class="metric-card">
            <div class="metric-label">Total Patients Analysés</div>
            <div class="metric-value" style="color: #2c3e50;">{data['total_patients']}</div>
        </div>
        """, unsafe_allow_html=True)
    with col2:
        st.markdown(f"""
        <div class="metric-card">
            <div class="metric-label">Cas Détectés (À Risque)</div>
            <div class="metric-value" style="color: #e74c3c;">{data['cas_a_risque']}</div>
        </div>
        """, unsafe_allow_html=True)
    with col3:
        st.markdown(f"""
        <div class="metric-card">
            <div class="metric-label">Sujets Sains / Faible Risque</div>
            <div class="metric-value" style="color: #2ecc71;">{data['cas_sains']}</div>
        </div>
        """, unsafe_allow_html=True)

    st.write("")
    st.write("")

    # 2. Tableau Récapitulatif Global
    st.subheader("📋 Tableau Synthétique des Diagnostics")
    
    table_data = []
    for p in results:
        table_data.append({
            "N° Patient": f"Patient #{p['patient_id']}",
            "Diagnostic": p["diagnostic"],
            "Score de Risque (%)": p["score_risque_pct"],
            "Statut Binaire": p["prediction"]
        })
    
    df_table = pd.DataFrame(table_data)
    
    # Affichage du tableau interactif
    st.dataframe(
        df_table,
        column_config={
            "Score de Risque (%)": st.column_config.ProgressColumn(
                "Score de Risque (%)",
                format="%.2f %%",
                min_value=0,
                max_value=100
            )
        },
        use_container_width=True,
        hide_index=True
    )

    st.divider()

    # 3. Inspection Individuelle & Graphique SHAP
    st.subheader("🔍 Explicabilité Individuelle & Facteurs Influençants (SHAP)")
    st.caption("Sélectionnez un patient pour visualiser son profil et les variables physiologiques ayant motivé la prédiction du modèle.")

    # Sélecteur de patient
    patient_ids = [f"Patient #{p['patient_id']} - {p['diagnostic']} ({p['score_risque_pct']:.2f} %)" for p in results]
    selected_option = st.selectbox("Sélectionner un dossier patient :", options=patient_ids)
    
    selected_idx = patient_ids.index(selected_option)
    patient_selected = results[selected_idx]

    # Disposition détaillée du patient sélectionné
    c_info, c_shap = st.columns([1, 1.4])

    with c_info:
        st.markdown(f"#### Fiche Patient #{patient_selected['patient_id']}")
        
        # Badge de diagnostic
        if patient_selected['prediction'] == 1:
            st.markdown('<div class="badge-risk">🚨 DIAGNOSTIC : À RISQUE CORONARIEN</div>', unsafe_allow_html=True)
        else:
            st.markdown('<div class="badge-safe">✅ DIAGNOSTIC : SAIN / FAIBLE RISQUE</div>', unsafe_allow_html=True)
        
        st.write("")
        st.metric("Score de Risque Estimé", f"{patient_selected['score_risque_pct']:.2f} %")
        
        st.markdown("**Constantes Physiologiques Saisies :**")
        df_pat_vars = pd.DataFrame([patient_selected["donnees_pat"]]).T
        df_pat_vars.columns = ["Valeur"]
        st.dataframe(df_pat_vars, use_container_width=True)

    with c_shap:
        st.markdown("#### Impact des Variables sur la Décision (SHAP)")
        
        # Décodage et affichage de l'image SHAP reçue en Base64
        img_bytes = base64.b64decode(patient_selected["shap_plot_base64"])
        image = Image.open(io.BytesIO(img_bytes))
        
        st.image(image, use_container_width=True)
        
        st.caption("""
        * **Barres Rouges (à droite) :** Facteurs physiologiques qui augmentent la suspicion de maladie coronarienne chez ce patient.
        * **Barres Vertes (à gauche) :** Facteurs protecteurs qui diminuent le score de risque.
        """)

    # Option d'export des prédictions
    st.divider()
    csv_download = df_table.to_csv(index=False).encode('utf-8')
    st.download_button(
        label="📥 Télécharger le rapport de prédictions complet (CSV)",
        data=csv_download,
        file_name="rapport_predictions_cardiopredict.csv",
        mime="text/csv",
        use_container_width=True
    )