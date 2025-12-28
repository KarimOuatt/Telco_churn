import streamlit as st
import pandas as pd
import joblib
import numpy as np

#Configuration de la page
st.set_page_config(page_title="Churn predictor", page_icon=":material/batch_prediction:")

st.title("Prédiction de départs de clients")
st.write("Entrez les informations du client pour estimer son risque de départ.")

#Chargement des outils (Modèle + structure de données)
@st.cache_resource
def load_tools():
    model = joblib.load("models/churn_model.pkl")
    features_names = pd.read_csv("data/processed/x_train.csv", nrows=1).columns.tolist()
    return model, features_names

model, feature_names = load_tools()

#L'interface (Inputs Utilisateur)
st.sidebar.header("Profil du client")

#Données numériques
tenure = st.sidebar.slider("Ancienneté (Mois)", 0, 72, 12)
monthly_charges = st.sidebar.number_input("Facture Mensuelle ($)", min_value=18.0, max_value=120.0, value=70.0)
total_charges = st.sidebar.number_input("Facture Totale ($)", min_value=0.0, value=tenure * monthly_charges)

#Données Catégorielles (Dropdowns)
internet_service = st.sidebar.selectbox("Service Internet", ["DSL", "Fiber optic", "No"])
contract = st.sidebar.selectbox("Type de Contrat", ["Month-to-month", "One year", "Two year"])
payment_method = st.sidebar.selectbox("Moyen de Paiement", ["Electronic check", "Mailed check", "Bank transfer", "Credit card"])
tech_support = st.sidebar.selectbox("Support Technique ?", ["Yes", "No", "No internet service"])
online_security = st.sidebar.selectbox("Sécurité en ligne ?", ["Yes", "No", "No internet service"])

# 4. Préparation des données pour l'IA (Le Mapping)
input_data = {col: 0 for col in feature_names}

input_data['tenure'] = tenure
input_data['MonthlyCharges'] = monthly_charges
input_data['TotalCharges'] = total_charges

# --- Mapping des catégories ---
if internet_service == "Fiber optic":
    if 'InternetService_Fiber optic' in input_data:
        input_data['InternetService_Fiber optic'] = 1
elif internet_service == "No":
    if 'InternetService_No' in input_data:
        input_data['InternetService_No'] = 1

if contract == "One year":
    if 'Contract_One year' in input_data:
        input_data['Contract_One year'] = 1
elif contract == "Two year":
    if 'Contract_Two year' in input_data:
        input_data['Contract_Two year'] = 1

if payment_method == "Electronic check":
    if 'PaymentMethod_Electronic check' in input_data:
        input_data['PaymentMethod_Electronic check'] = 1
# (Tu peux ajouter les autres si nécessaire, ex: TechSupport)

# --- CRUCIAL : On crée le DataFrame ICI (avant le bouton) ---
df_input = pd.DataFrame([input_data])

# 5. La Prédiction (Le bouton ne sert plus qu'à afficher le résultat)
if st.button("Lancer la Prédiction"):
    prediction = model.predict(df_input)[0]
    probability = model.predict_proba(df_input)[0][1]

    st.divider()
    
    if prediction == 1:
        st.error(f"🔴 ALERTE : Ce client risque de partir ! (Probabilité : {probability:.1%})")
        st.write("Conseil : Proposez-lui une réduction ou un contrat long terme.")
    else:
        st.success(f"🟢 Tout va bien : Client fidèle. (Probabilité de départ : {probability:.1%})")

# --- ZONE DE DÉBOGAGE ---
st.divider()
if st.checkbox("Afficher les données techniques (Debug)"):
    st.subheader("Ce que l'on envoie au modèle :")
    st.write(df_input) # Maintenant ça marche car df_input est défini au-dessus !