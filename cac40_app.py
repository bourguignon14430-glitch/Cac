import pandas as pd
import streamlit as st
import yfinance as yf

st.set_page_config(page_title="CAC40 – signaux", layout="centered")

# Les 40 valeurs du CAC40 (modifiable : nom -> code Yahoo)
ACTIONS = {
    "Accor": "AC.PA",
    "Air Liquide": "AI.PA",
    "Airbus": "AIR.PA",
    "ArcelorMittal": "MT.PA",
    "AXA": "CS.PA",
    "BNP Paribas": "BNP.PA",
    "Bouygues": "EN.PA",
    "Bureau Veritas": "BVI.PA",
    "Capgemini": "CAP.PA",
    "Carrefour": "CA.PA",
    "Crédit Agricole": "ACA.PA",
    "Danone": "BN.PA",
    "Dassault Systèmes": "DSY.PA",
    "Eiffage": "FGR.PA",
    "Engie": "ENGI.PA",
    "EssilorLuxottica": "EL.PA",
    "Eurofins": "ERF.PA",
    "Hermès": "RMS.PA",
    "Kering": "KER.PA",
    "Legrand": "LR.PA",
    "L'Oréal": "OR.PA",
    "LVMH": "MC.PA",
    "Michelin": "ML.PA",
    "Orange": "ORA.PA",
    "Pernod Ricard": "RI.PA",
    "Publicis": "PUB.PA",
    "Renault": "RNO.PA",
    "Safran": "SAF.PA",
    "Saint-Gobain": "SGO.PA",
    "Sanofi": "SAN.PA",
    "Schneider Electric": "SU.PA",
    "Société Générale": "GLE.PA",
    "Stellantis": "STLAP.PA",
    "STMicroelectronics": "STMPA.PA",
    "Teleperformance": "TEP.PA",
    "Thales": "HO.PA",
    "TotalEnergies": "TTE.PA",
    "Unibail-Rodamco-Westfield": "URW.PA",
    "Veolia": "VIE.PA",
    "Vinci": "DG.PA",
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
        list(ACTIONS.values()), period="5y", auto_adjust=True, progress=False
    )
    return donnees


def decision(rsi):
    if rsi < RSI_ACHAT:
        return "ACHETER"
    if rsi > RSI_VENTE:
        return "VENDRE"
    return "RIEN FAIRE"


def analyser(montant):
    cours = charger_cours()["Close"]
    lignes = []
    st.session_state["manquantes"] = []
    for nom, code in ACTIONS.items():
        if code not in cours.columns or len(cours[code].dropna()) < 200:
            st.session_state["manquantes"].append(nom)
            continue
        c = cours[code].dropna()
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
    df = pd.DataFrame(lignes)
    if not df.empty:
        df = df.sort_values("RSI").reset_index(drop=True)
    return df


def clore(nom, pos, date_sortie, prix_sortie, motif):
    gain = pos["qte"] * (prix_sortie - pos["prix"]) - 2 * FRAIS_ORDRE
    investi = pos["qte"] * pos["prix"]
    return {
        "Action": nom,
        "Entrée": pos["date"].date(),
        "Sortie": date_sortie.date(),
        "Durée (j)": (date_sortie - pos["date"]).days,
        "Gain (€)": round(gain, 2),
        "Gain (%)": round(gain / investi * 100, 2),
        "Motif": motif,
    }


def backtest(montant, stop_pct):
    """Achat à l'ouverture du lendemain d'un RSI < 40, vente à l'ouverture du
    lendemain d'un RSI > 70 ou d'une clôture sous le stop. Frais fixes par ordre."""
    donnees = charger_cours()
    cours, ouvertures = donnees["Close"], donnees["Open"]
    trades = []
    for nom, code in ACTIONS.items():
        if code not in cours.columns:
            continue
        d = pd.DataFrame({"c": cours[code], "o": ouvertures[code]}).dropna()
        if len(d) < 60:
            continue
        r = calcul_rsi(d["c"])
        position = None
        for i in range(15, len(d) - 1):
            date_suiv = d.index[i + 1]
            prix_suiv = d["o"].iloc[i + 1]
            if position is None:
                if r.iloc[i] < RSI_ACHAT:
                    qte = int(montant // prix_suiv)
                    if qte > 0:
                        position = {"qte": qte, "prix": prix_suiv, "date": date_suiv}
            else:
                motif = None
                if stop_pct > 0 and d["c"].iloc[i] <= position["prix"] * (1 - stop_pct / 100):
                    motif = "Stop"
                elif r.iloc[i] > RSI_VENTE:
                    motif = "RSI > 70"
                if motif:
                    trades.append(clore(nom, position, date_suiv, prix_suiv, motif))
                    position = None
        if position is not None:
            trades.append(clore(nom, position, d.index[-1], d["c"].iloc[-1], "En cours"))
    df = pd.DataFrame(trades)
    if not df.empty:
        df = df.sort_values("Entrée").reset_index(drop=True)
    return df


def positions_simultanees(df):
    evenements = []
    for _, t in df.iterrows():
        evenements.append((t["Entrée"], 1))
        evenements.append((t["Sortie"], -1))
    evenements.sort(key=lambda e: (e[0], e[1]))
    courant = maxi = 0
    for _, delta in evenements:
        courant += delta
        maxi = max(maxi, courant)
    return maxi


def couleur(valeur):
    if valeur == "ACHETER":
        return "background-color: #1b7f3b; color: white; font-weight: bold"
    if valeur == "VENDRE":
        return "background-color: #b3261e; color: white; font-weight: bold"
    return ""


st.title("CAC40 – 40 valeurs")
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

        if st.session_state.get("manquantes"):
            st.warning(
                "Pas de données pour : " + ", ".join(st.session_state["manquantes"])
            )
        st.dataframe(
            df.style.map(couleur, subset=["Décision"]),
            use_container_width=True,
            hide_index=True,
        )
        st.caption(
            "Signaux indicatifs basés sur le RSI 14 jours. "
            "Ils ne garantissent pas un gain."
        )


st.divider()
st.subheader("Backtest sur 5 ans")
stop_pct = st.number_input(
    "Stop (%) : vente si la clôture passe sous le prix d'achat − ce %. 0 = pas de stop",
    min_value=0.0,
    max_value=30.0,
    value=6.0,
    step=1.0,
)

if st.button("Lancer le backtest", use_container_width=True):
    with st.spinner("Calcul en cours…"):
        st.session_state["backtest"] = backtest(montant, stop_pct)

if "backtest" in st.session_state:
    bt = st.session_state["backtest"]
    if bt.empty:
        st.info("Aucun trade sur la période avec ces règles.")
    else:
        clos = bt[bt["Motif"] != "En cours"]
        en_cours = len(bt) - len(clos)
        if clos.empty:
            st.info("Aucun trade clôturé sur la période.")
        else:
            c1, c2 = st.columns(2)
            c1.metric("Trades clôturés", len(clos))
            c2.metric("Gain total net (€)", f"{clos['Gain (€)'].sum():,.0f}".replace(",", " "))
            c1.metric("Trades gagnants", f"{(clos['Gain (€)'] > 0).mean() * 100:.0f} %")
            c2.metric("Gain moyen / trade", f"{clos['Gain (%)'].mean():.2f} %")
            c1.metric("Durée moyenne", f"{clos['Durée (j)'].mean():.0f} jours")
            c2.metric("Sorties au stop", f"{(clos['Motif'] == 'Stop').mean() * 100:.0f} %")
            c1.metric("Meilleur trade", f"{clos['Gain (%)'].max():.1f} %")
            c2.metric("Pire trade", f"{clos['Gain (%)'].min():.1f} %")
            st.caption(
                f"Capital maximum mobilisé en même temps : "
                f"{positions_simultanees(bt) * montant:,.0f} €".replace(",", " ")
                + f" ({positions_simultanees(bt)} positions). "
                f"Frais inclus : {FRAIS_ORDRE:.2f} € par ordre."
            )
        if en_cours:
            st.caption(f"{en_cours} position(s) encore ouverte(s), non comptées dans les statistiques.")
        with st.expander("Voir tous les trades"):
            st.dataframe(bt, use_container_width=True, hide_index=True)
        st.caption(
            "Test sur le passé avec les seuils RSI 40/70 : il ne garantit pas les résultats futurs. "
            "Aucune limite de capital n'est appliquée."
        )
