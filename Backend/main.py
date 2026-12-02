import io
import base64
import joblib
import shap
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
from fastapi import FastAPI, UploadFile, File, HTTPException
from fastapi.middleware.cors import CORSMiddleware
from pathlib import Path



app = FastAPI(
    title="CardioPredict Engine - FastAPI Backend",
    description="API de calcul de risque coronarien et d'explicabilité clinique via XGBoost & SHAP.",
    version="2.0.0"
)

# Configuration CORS pour autoriser Streamlit
app.add_middleware(
    CORSMiddleware,
    allow_origins=["*"],
    allow_credentials=True,
    allow_methods=["*"],
    allow_headers=["*"],
)

# ==============================================================================
# CHARGEMENT DES FICHIERS .PKL
# ==============================================================================
# try:
#     model = joblib.load("xgb_model.pkl")
#     preprocessor = joblib.load("preprocessor_xgb.pkl")
#     explainer = shap.TreeExplainer(model)
#     print("✅ Modèle xgb_model.pkl et préprocesseur preprocessor_xgb.pkl chargés avec succès.")
# except Exception as e:
#     print(f"⚠️ Erreur lors du chargement des fichiers .pkl : {e}")
#     model = None
#     preprocessor = None
#     explainer = None

BASE_DIR = Path(__file__).resolve().parent


def _resolve_artifact(filename: str) -> Path:
    candidates = [
        BASE_DIR / filename,
        BASE_DIR.parent / filename,
        BASE_DIR / "models" / filename,
        BASE_DIR.parent / "models" / filename,
    ]
    for path in candidates:
        if path.exists():
            return path
    return BASE_DIR / filename


try:
    model_path = _resolve_artifact("xgb_model.pkl")
    preprocessor_path = _resolve_artifact("preprocessor_xgb.pkl")

    model = joblib.load(model_path)
    preprocessor = joblib.load(preprocessor_path)
    explainer = shap.TreeExplainer(model)
    print(f"✅ Modèle ({model_path.name}) et préprocesseur ({preprocessor_path.name}) chargés avec succès.")
except Exception as e:
    print(f"⚠️ Erreur lors du chargement des fichiers .pkl : {e}")
    model = None
    preprocessor = None
    explainer = None




def generer_graphique_shap_patient(shap_val, feature_names, input_data_row, top_k=6) -> str:
    """
    Génère un graphique SHAP propre et épuré pour un patient donné,
    puis le convertit en chaîne Base64 PNG.
    """
    # Sélection des top_k variables les plus influentes
    indices = np.argsort(np.abs(shap_val))[::-1][:top_k]
    
    # Noms et impacts
    noms = [f"{feature_names[i]} ({input_data_row[feature_names[i]]})" for i in indices]
    impacts = [shap_val[i] for i in indices]

    # Inversion pour affichage de haut en bas
    noms.reverse()
    impacts.reverse()

    # Style visuel médical
    fig, ax = plt.subplots(figsize=(8, 4), dpi=130)
    couleurs = ['#e74c3c' if imp > 0 else '#2ecc71' for imp in impacts]
    
    bars = ax.barh(noms, impacts, color=couleurs, height=0.55, edgecolor='none')
    ax.axvline(0, color='#7f8c8d', linewidth=0.9, linestyle='--')
    
    # Nettoyage des bordures
    for spine in ['top', 'right', 'left', 'bottom']:
        ax.spines[spine].set_visible(False)

    ax.set_title("Facteurs d'influence clinique (Analyse SHAP)", fontsize=11, fontweight='bold', pad=15, color='#2c3e50')
    ax.set_xlabel("Impact sur le diagnostic (Vert = Réduit le risque | Rouge = Augmente le risque)", fontsize=9, color='#7f8c8d')
    ax.tick_params(axis='both', which='both', length=0, labelsize=9)
    plt.tight_layout()

    # Conversion en Base64
    buf = io.BytesIO()
    plt.savefig(buf, format='png', bbox_inches='tight', transparent=True)
    plt.close(fig)
    buf.seek(0)
    return base64.b64encode(buf.read()).decode('utf-8')


@app.get("/")
def check_health():
    return {
        "status": "online",
        "model_loaded": model is not None,
        "preprocessor_loaded": preprocessor is not None
    }


@app.post("/predict/csv")
async def predict_batch_csv(file: UploadFile = File(...)):
    """
    Prend un fichier CSV en entrée, applique le préprocesseur et le modèle XGBoost,
    puis retourne les prédictions, le score en % à 2 décimales et le graphique SHAP Base64.
    """
    if not model or not preprocessor:
        raise HTTPException(status_code=500, detail="Le modèle ou le préprocesseur .pkl n'est pas chargé.")

    if not file.filename.endswith('.csv'):
        raise HTTPException(status_code=400, detail="Format de fichier non supporté. Veuillez envoyer un CSV.")

    try:
        contents = await file.read()
        df = pd.read_csv(io.BytesIO(contents))

        # Suppression éventuelle de la colonne cible si présente
        df_features = df.copy()
        for col_target in ['HeartDisease', 'target', 'heartdisease']:
            if col_target in df_features.columns:
                df_features = df_features.drop(columns=[col_target])

        # 1. Prétraitement & Prédiction
        X_clean = preprocessor.transform(df_features)
        probabilites = model.predict_proba(X_clean)[:, 1]

        # 2. Explicabilité SHAP
        feature_names = df_features.columns.tolist()
        shap_vals = explainer(X_clean)
        vals_matrix = shap_vals.values if hasattr(shap_vals, 'values') else shap_vals

        # 3. Assemblage des résultats par patient
        patients_results = []
        for i in range(len(df_features)):
            score = round(float(probabilites[i]) * 100, 2)
            is_risk = probabilites[i] >= 0.5
            diag = "À Risque" if is_risk else "Sain"
            
            row_dict = df_features.iloc[i].to_dict()
            plot_b64 = generer_graphique_shap_patient(vals_matrix[i], feature_names, row_dict)

            patients_results.append({
                "patient_id": i + 1,
                "prediction": int(is_risk),
                "diagnostic": diag,
                "score_risque_pct": score,
                "donnees_pat": row_dict,
                "shap_plot_base64": plot_b64
            })

        return {
            "total_patients": len(patients_results),
            "cas_a_risque": sum(1 for p in patients_results if p["prediction"] == 1),
            "cas_sains": sum(1 for p in patients_results if p["prediction"] == 0),
            "results": patients_results
        }

    except Exception as e:
        raise HTTPException(status_code=500, detail=f"Erreur lors du traitement du fichier CSV : {str(e)}")