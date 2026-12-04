import pandas as pd
import streamlit as st
import yfinance as yf

st.set_page_config(page_title="CAC40 – signaux", layout="centered")

# 10 plus grosses capitalisations du CAC40 (modifiable : nom -> code Yahoo)
ACTIONS = {
    "LVMH": "MC.PA",
    "Hermès": "RMS.PA",
    "TotalEnergies": "TTE.PA",
    "Sanofi": "SAN.PA",
    "Schneider Electric": "SU.PA",
    "Airbus": "AIR.PA",
    "L'Oréal": "OR.PA",
    "Safran": "SAF.PA",
    "Air Liquide": "AI.PA",
    "EssilorLuxottica": "EL.PA",
}

RSI_ACHAT = 40
RSI_VENTE = 70
FRAIS_ORDRE = 1.90  # frais fixes par ordre (achat ou vente), en euros


def calcul_rsi(cours, n=14):
    delta = cours.diff()
    hausses = delta.clip(lower=0).ewm(alpha=1 / n, adjust=False).mean()
    baisses = (-delta.clip(upper=0)).ewm(alpha=1 / n, adjust=False).mean()
    return 100 - 100 / (1 + hausses / baisses)


def calcul_macd(cours):
    macd = cours.ewm(span=12, adjust=False).mean() - cours.ewm(span=26, adjust=False).mean()
    signal = macd.ewm(span=9, adjust=False).mean()
    return macd, signal


@st.cache_data(ttl=900)
def charger_cours():
    donnees = yf.download(
        list(ACTIONS.values()), period="2y", auto_adjust=True, progress=False
    )
    return donnees["Close"]


def decision(rsi):
    if rsi < RSI_ACHAT:
        return "ACHETER"
    if rsi > RSI_VENTE:
        return "VENDRE"
    return "RIEN FAIRE"


def analyser(montant):
    cours = charger_cours()
    lignes = []
    for nom, code in ACTIONS.items():
        if code not in cours.columns:
            continue
        c = cours[code].dropna()
        if len(c) < 200:
            continue
        rsi = calcul_rsi(c).iloc[-1]
        momentum = c.iloc[-1] - c.iloc[-11]
        macd, signal = calcul_macd(c)
        mm200 = c.rolling(200).mean().iloc[-1]
        prix = c.iloc[-1]
        quantite = int(montant // prix)
        if quantite > 0:
            frais_total = 2 * FRAIS_ORDRE
            seuil = round(prix + frais_total / quantite, 2)
        else:
            seuil = None
        lignes.append(
            {
                "Action": nom,
                "Cours (€)": round(c.iloc[-1], 2),
                "RSI": round(rsi, 1),
                "Momentum 10j (€)": round(momentum, 2),
                "MACD": "Haussier" if macd.iloc[-1] > signal.iloc[-1] else "Baissier",
                "Moy. 200j (€)": round(mm200, 2),
                "Vs moy. 200j": "Au-dessus" if c.iloc[-1] > mm200 else "En dessous",
                "Quantité": quantite,
                "Revente mini (€)": seuil,
                "Décision": decision(rsi),
            }
        )
    return pd.DataFrame(lignes)


def couleur(valeur):
    if valeur == "ACHETER":
        return "background-color: #1b7f3b; color: white; font-weight: bold"
    if valeur == "VENDRE":
        return "background-color: #b3261e; color: white; font-weight: bold"
    return ""


st.title("CAC40 – 10 plus grosses valeurs")
st.caption(f"Acheter si RSI < {RSI_ACHAT} · Vendre si RSI > {RSI_VENTE} · sinon rien faire")

montant = st.number_input(
    "Montant investi par action (€)", min_value=100, value=1000, step=100
)
frais_aller_retour = 2 * FRAIS_ORDRE
st.caption(
    f"Frais : {FRAIS_ORDRE:.2f} € par ordre, soit {frais_aller_retour:.2f} € l'aller-retour "
    f"({frais_aller_retour / montant * 100:.2f} % de {montant} €). "
    "« Revente mini » = cours de revente à partir duquel tu couvres les frais."
)

if st.button("Voir les positions à prendre", type="primary", use_container_width=True):
    st.session_state["resultat"] = analyser(montant)

if "resultat" in st.session_state:
    df = st.session_state["resultat"]
    if df.empty:
        st.error("Aucune donnée reçue de Yahoo Finance. Réessaie dans quelques minutes.")
    else:
        for decision_voulue, titre in [
            ("ACHETER", "À acheter"),
            ("VENDRE", "À vendre (si tu les détiens)"),
            ("RIEN FAIRE", "Rien à faire"),
        ]:
            noms = df.loc[df["Décision"] == decision_voulue, "Action"].tolist()
            st.write(f"**{titre} :** " + (", ".join(noms) if noms else "aucune"))

        st.dataframe(
            df.style.map(couleur, subset=["Décision"]),
            use_container_width=True,
            hide_index=True,
        )
        st.caption(
            "Signaux indicatifs basés sur le RSI 14 jours. "
            "Ils ne garantissent pas un gain."
        )
