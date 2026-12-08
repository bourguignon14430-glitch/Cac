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

# Les 10 plus grosses capitalisations (pour restreindre l'univers)
TOP10 = [
    "LVMH", "Hermès", "TotalEnergies", "Sanofi", "Schneider Electric",
    "Airbus", "L'Oréal", "Safran", "Air Liquide", "EssilorLuxottica",
]

RSI_ACHAT = 40
RSI_VENTE = 70
RSI_PERIODE = 14
FRAIS_ORDRE = 1.90  # frais fixes par ordre (achat ou vente), en euros


def calcul_rsi(cours, n=None):
    n = n or RSI_PERIODE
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
    return yf.download(
        list(ACTIONS.values()), period="5y", auto_adjust=True, progress=False
    )


def decision(rsi):
    if rsi < RSI_ACHAT:
        return "ACHETER"
    if rsi > RSI_VENTE:
        return "VENDRE"
    return "RIEN FAIRE"


def analyser(montant, objectif_pct, stop_pct):
    cours = charger_cours()["Close"]
    lignes = []
    manquantes = []
    for nom, code in ACTIONS.items():
        if code not in cours.columns or len(cours[code].dropna()) < 200:
            manquantes.append(nom)
            continue
        c = cours[code].dropna()
        rsi = calcul_rsi(c).iloc[-1]
        momentum = c.iloc[-1] - c.iloc[-11]
        macd, signal = calcul_macd(c)
        mm200 = c.rolling(200).mean().iloc[-1]
        prix = c.iloc[-1]
        quantite = int(montant // prix)
        seuil = round(prix + 2 * FRAIS_ORDRE / quantite, 2) if quantite > 0 else None
        lignes.append(
            {
                "Action": nom,
                "Cours (€)": round(prix, 2),
                "RSI": round(rsi, 1),
                "Momentum 10j (€)": round(momentum, 2),
                "MACD": "Haussier" if macd.iloc[-1] > signal.iloc[-1] else "Baissier",
                "Moy. 200j (€)": round(mm200, 2),
                "Vs moy. 200j": "Au-dessus" if prix > mm200 else "En dessous",
                "Quantité": quantite,
                "Revente mini (€)": seuil,
                "Objectif (€)": round(prix * (1 + objectif_pct / 100), 2) if objectif_pct > 0 else None,
                "Stop (€)": round(prix * (1 - stop_pct / 100), 2) if stop_pct > 0 else None,
                "Décision": decision(rsi),
            }
        )
    df = pd.DataFrame(lignes)
    if not df.empty:
        df = df.sort_values("RSI").reset_index(drop=True)
    return df, manquantes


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


def backtest(montant, capital, stop_pct, objectif_pct, duree_max, noms):
    """Portefeuille limité à capital // montant positions en même temps.
    Achat à l'ouverture du lendemain d'un RSI < 40 (RSI le plus bas d'abord si
    plus de signaux que de places), vente à l'ouverture du lendemain d'une
    clôture sous le stop, d'une clôture à +objectif %, d'un RSI > 70 ou
    après duree_max jours de bourse de détention (0 = pas de limite).
    Frais fixes par ordre."""
    donnees = charger_cours()
    cours, ouvertures = donnees["Close"], donnees["Open"]
    noms = [n for n in noms if ACTIONS[n] in cours.columns]
    c = pd.DataFrame({n: cours[ACTIONS[n]] for n in noms})
    o = pd.DataFrame({n: ouvertures[ACTIONS[n]] for n in noms})
    r = pd.DataFrame({n: calcul_rsi(c[n].dropna()) for n in noms}).reindex(c.index)

    max_pos = int(capital // montant)
    dates = c.index
    positions, trades = {}, []

    for i in range(15, len(dates) - 1):
        suiv = dates[i + 1]
        sorties = set()
        for nom, pos in list(positions.items()):
            prix_suiv = o[nom].iloc[i + 1]
            if pd.isna(prix_suiv):
                continue
            cl, rs = c[nom].iloc[i], r[nom].iloc[i]
            motif = None
            if stop_pct > 0 and not pd.isna(cl) and cl <= pos["prix"] * (1 - stop_pct / 100):
                motif = "Stop"
            elif objectif_pct > 0 and not pd.isna(cl) and cl >= pos["prix"] * (1 + objectif_pct / 100):
                motif = "Objectif"
            elif not pd.isna(rs) and rs > RSI_VENTE:
                motif = "RSI vente"
            elif duree_max > 0 and (i + 1 - pos["idx"]) >= duree_max:
                motif = "Durée max"
            if motif:
                trades.append(clore(nom, pos, suiv, prix_suiv, motif))
                del positions[nom]
                sorties.add(nom)

        libres = max_pos - len(positions)
        if libres > 0:
            ligne = r.iloc[i]
            candidats = ligne[ligne < RSI_ACHAT].dropna().sort_values()
            for nom in candidats.index:
                if libres <= 0:
                    break
                if nom in positions or nom in sorties:
                    continue
                prix_suiv = o[nom].iloc[i + 1]
                if pd.isna(prix_suiv) or prix_suiv <= 0:
                    continue
                qte = int(montant // prix_suiv)
                if qte <= 0:
                    continue
                positions[nom] = {"qte": qte, "prix": prix_suiv, "date": suiv, "idx": i + 1}
                libres -= 1

    for nom, pos in positions.items():
        dernier = c[nom].dropna().iloc[-1]
        trades.append(clore(nom, pos, dates[-1], dernier, "En cours"))

    df = pd.DataFrame(trades)
    if not df.empty:
        df = df.sort_values("Entrée").reset_index(drop=True)

    # Comparaison : acheter et garder toutes les valeurs à parts égales
    rendements = []
    for n in noms:
        s = c[n].dropna()
        if len(s) > 16:
            rendements.append(s.iloc[-1] / s.iloc[15] - 1)
    achat_garde = sum(rendements) / len(rendements) * 100 if rendements else None
    annees = (dates[-1] - dates[15]).days / 365
    return df, max_pos, achat_garde, annees


def resume(bt, engage, annees):
    clos = bt[bt["Motif"] != "En cours"]
    if clos.empty:
        return None
    total = clos["Gain (€)"].sum()
    return {
        "Trades": len(clos),
        "Gain net (€)": round(total),
        "Rendement / an (%)": round(total / engage / annees * 100, 1),
        "Gagnants (%)": round((clos["Gain (€)"] > 0).mean() * 100),
        "Durée moy. (j)": round(clos["Durée (j)"].mean()),
        "Sorties objectif (%)": round((clos["Motif"] == "Objectif").mean() * 100),
        "Sorties stop (%)": round((clos["Motif"] == "Stop").mean() * 100),
        "Sorties durée (%)": round((clos["Motif"] == "Durée max").mean() * 100),
        "Frais (€)": round(len(clos) * 2 * FRAIS_ORDRE),
    }


def etude_rebonds(noms, objectif, horizon, stop_pct, sous_mm200):
    """Cherche dans le passé les épisodes où le RSI passait sous 40 (et, au choix,
    sous la moyenne à 200 jours) puis regarde ce que l'action a fait ensuite :
    entrée à l'ouverture du lendemain, suivi sur `horizon` jours de bourse."""
    donnees = charger_cours()
    cours, ouvertures = donnees["Close"], donnees["Open"]
    classement, episodes = [], []
    for nom in noms:
        code = ACTIONS[nom]
        if code not in cours.columns:
            continue
        d = pd.DataFrame({"c": cours[code], "o": ouvertures[code]}).dropna()
        if len(d) < 260:
            continue
        r = calcul_rsi(d["c"])
        mm = d["c"].rolling(200).mean()
        vol = d["c"].pct_change().std() * (252 ** 0.5) * 100
        evts = []
        i = 200
        while i < len(d) - 1:
            if r.iloc[i] < RSI_ACHAT and (not sous_mm200 or d["c"].iloc[i] < mm.iloc[i]):
                fen = d["c"].iloc[i + 1 : i + 1 + horizon]
                if len(fen) < horizon:
                    break  # épisode trop récent pour être jugé
                entree = d["o"].iloc[i + 1]
                cible = (fen >= entree * (1 + objectif / 100)).to_numpy()
                chute = (
                    (fen <= entree * (1 - stop_pct / 100)).to_numpy()
                    if stop_pct > 0
                    else None
                )
                jo = int(cible.argmax()) if cible.any() else None
                js = int(chute.argmax()) if chute is not None and chute.any() else None
                evts.append(
                    {
                        "Action": nom,
                        "Date du signal": d.index[i].date(),
                        "RSI": round(r.iloc[i], 1),
                        "Hausse max (%)": round((fen.max() / entree - 1) * 100, 1),
                        "Baisse max (%)": round((fen.min() / entree - 1) * 100, 1),
                        "Objectif atteint": "Oui" if jo is not None else "Non",
                        "Objectif avant stop": "Oui" if jo is not None and (js is None or jo < js) else "Non",
                    }
                )
                i += horizon  # un seul comptage par épisode
            else:
                i += 1
        if evts:
            e = pd.DataFrame(evts)
            classement.append(
                {
                    "Action": nom,
                    "Volatilité annuelle (%)": round(vol),
                    "Épisodes": len(e),
                    "Objectif atteint (%)": round((e["Objectif atteint"] == "Oui").mean() * 100),
                    "Objectif avant stop (%)": round((e["Objectif avant stop"] == "Oui").mean() * 100),
                    "Hausse max médiane (%)": round(e["Hausse max (%)"].median(), 1),
                    "Baisse max médiane (%)": round(e["Baisse max (%)"].median(), 1),
                }
            )
            episodes.append(e)
    cl = pd.DataFrame(classement)
    if not cl.empty:
        cl = cl.sort_values("Objectif avant stop (%)", ascending=False).reset_index(drop=True)
    ep = pd.concat(episodes, ignore_index=True) if episodes else pd.DataFrame()
    return cl, ep


def couleur(valeur):
    if valeur == "ACHETER":
        return "background-color: #1b7f3b; color: white; font-weight: bold"
    if valeur == "VENDRE":
        return "background-color: #b3261e; color: white; font-weight: bold"
    return ""


st.title("CAC40 – 40 valeurs")
montant = st.number_input("Montant par action (€)", min_value=100, value=700, step=100)
capital = st.number_input("Capital maximum mobilisé en même temps (€)", min_value=100, value=5000, step=500)
objectif_pct = st.number_input(
    "Objectif de vente (%) : vente dès que la clôture atteint le prix d'achat + ce %. 0 = pas d'objectif",
    min_value=0.0, max_value=30.0, value=5.0, step=0.5,
)
stop_pct = st.number_input(
    "Stop (%) : vente si la clôture passe sous le prix d'achat − ce %. 0 = pas de stop",
    min_value=0.0, max_value=30.0, value=6.0, step=1.0,
)
duree_max = st.number_input(
    "Durée maximale de détention (jours de bourse) : vente systématique passé ce délai. "
    "5 = 1 semaine, 21 = 1 mois. 0 = pas de limite",
    min_value=0, max_value=250, value=0, step=1,
)
RSI_ACHAT = st.number_input(
    "RSI : seuil d'achat (achat si le RSI passe sous ce niveau)",
    min_value=5.0, max_value=60.0, value=float(RSI_ACHAT), step=1.0,
)
RSI_VENTE = st.number_input(
    "RSI : seuil de vente (vente si le RSI passe au-dessus de ce niveau)",
    min_value=40.0, max_value=95.0, value=float(RSI_VENTE), step=1.0,
)
RSI_PERIODE = st.number_input(
    "RSI : période (jours de bourse)", min_value=2, max_value=50, value=int(RSI_PERIODE), step=1,
)
if RSI_ACHAT >= RSI_VENTE:
    st.error("Le seuil d'achat doit être inférieur au seuil de vente.")
    st.stop()
st.caption(
    f"Acheter si RSI({RSI_PERIODE}) < {RSI_ACHAT:g} · Vendre si RSI > {RSI_VENTE:g} · sinon rien faire"
)

# Les résultats affichés sont effacés quand un réglage change
reglages = (RSI_ACHAT, RSI_VENTE, RSI_PERIODE, montant, capital, objectif_pct, stop_pct, duree_max)
if st.session_state.get("reglages") != reglages:
    for cle in ["resultat", "backtest", "comparaison", "comparaison_durees", "rebonds"]:
        st.session_state.pop(cle, None)
    st.session_state["reglages"] = reglages

max_pos = max(int(capital // montant), 1)
frais_ar = 2 * FRAIS_ORDRE
st.caption(
    f"{max_pos} positions au maximum en même temps. "
    f"Frais : {FRAIS_ORDRE:.2f} € par ordre, soit {frais_ar:.2f} € l'aller-retour "
    f"({frais_ar / montant * 100:.2f} % de {montant} €). "
    "« Revente mini » = cours à partir duquel la revente couvre les frais."
)

if st.button("Voir les positions à prendre", type="primary", use_container_width=True):
    st.session_state["resultat"] = analyser(montant, objectif_pct, stop_pct)

if "resultat" in st.session_state:
    df, manquantes = st.session_state["resultat"]
    if df.empty:
        st.error("Aucune donnée reçue de Yahoo Finance. Réessaie dans quelques minutes.")
    else:
        a_acheter = df.loc[df["Décision"] == "ACHETER", "Action"].tolist()
        st.write(
            "**À acheter en priorité :** "
            + (", ".join(a_acheter[:max_pos]) if a_acheter else "aucune")
        )
        if len(a_acheter) > max_pos:
            st.write("**En attente (plus de signaux que de places) :** " + ", ".join(a_acheter[max_pos:]))
        a_vendre = df.loc[df["Décision"] == "VENDRE", "Action"].tolist()
        st.write("**À vendre (si tu les détiens) :** " + (", ".join(a_vendre) if a_vendre else "aucune"))
        st.write(f"**Rien à faire :** {(df['Décision'] == 'RIEN FAIRE').sum()} valeurs")
        if manquantes:
            st.warning("Pas de données pour : " + ", ".join(manquantes))
        st.dataframe(df.style.map(couleur, subset=["Décision"]), use_container_width=True, hide_index=True)
        st.caption("Signaux indicatifs basés sur le RSI 14 jours. Ils ne garantissent pas un gain.")

st.divider()
st.subheader("Backtest sur 5 ans")
top10 = st.checkbox("Limiter aux 10 plus grosses capitalisations")

if st.button("Lancer le backtest", use_container_width=True):
    with st.spinner("Calcul en cours…"):
        noms = TOP10 if top10 else list(ACTIONS)
        st.session_state["backtest"] = backtest(montant, capital, stop_pct, objectif_pct, duree_max, noms)
        st.session_state["bt_capital"] = max_pos * montant

if "backtest" in st.session_state:
    bt, bt_max_pos, achat_garde, annees = st.session_state["backtest"]
    engage = st.session_state["bt_capital"]
    if bt.empty:
        st.info("Aucun trade sur la période avec ces règles.")
    else:
        clos = bt[bt["Motif"] != "En cours"]
        en_cours = len(bt) - len(clos)
        if clos.empty:
            st.info("Aucun trade clôturé sur la période.")
        else:
            total = clos["Gain (€)"].sum()
            c1, c2 = st.columns(2)
            c1.metric("Gain total net (€)", f"{total:,.0f}".replace(",", " "))
            c2.metric("Rendement par an sur le capital", f"{total / engage / annees * 100:.1f} %")
            c1.metric("Trades clôturés", len(clos))
            c2.metric("Frais totaux (€)", f"{len(clos) * 2 * FRAIS_ORDRE:,.0f}".replace(",", " "))
            c1.metric("Trades gagnants", f"{(clos['Gain (€)'] > 0).mean() * 100:.0f} %")
            c2.metric("Gain moyen / trade", f"{clos['Gain (%)'].mean():.2f} %")
            c1.metric("Durée moyenne", f"{clos['Durée (j)'].mean():.0f} jours")
            c2.metric("Sorties à l'objectif", f"{(clos['Motif'] == 'Objectif').mean() * 100:.0f} %")
            c1.metric("Sorties au stop", f"{(clos['Motif'] == 'Stop').mean() * 100:.0f} %")
            c2.metric(f"Sorties RSI > {RSI_VENTE}", f"{(clos['Motif'] == 'RSI vente').mean() * 100:.0f} %")
            c1.metric("Sorties durée max", f"{(clos['Motif'] == 'Durée max').mean() * 100:.0f} %")
            c2.metric("Meilleur trade", f"{clos['Gain (%)'].max():.1f} %")
            c1.metric("Pire trade", f"{clos['Gain (%)'].min():.1f} %")
            if achat_garde is not None:
                st.caption(
                    f"Pour comparer : acheter et garder toutes les valeurs à parts égales "
                    f"aurait donné environ {achat_garde / annees:.1f} % par an sur la même période "
                    f"(composition actuelle du CAC40, donc légèrement flatteur)."
                )
            st.caption(
                f"Au plus {bt_max_pos} positions en même temps, soit {engage:,.0f} € mobilisés au maximum. "
                f"Frais inclus : {FRAIS_ORDRE:.2f} € par ordre.".replace(",", " ")
            )
        if en_cours:
            st.caption(f"{en_cours} position(s) encore ouverte(s), non comptées dans les statistiques.")
        with st.expander("Voir tous les trades"):
            st.dataframe(bt, use_container_width=True, hide_index=True)
        st.caption("Test sur le passé : il ne garantit pas les résultats futurs.")


st.subheader("Comparer plusieurs objectifs")
st.caption("Même stop, mêmes montants : seul l'objectif de vente change (0 % = aucun objectif).")
if st.button("Comparer les objectifs 0 / 4 / 5 / 6 %", use_container_width=True):
    with st.spinner("Calcul en cours…"):
        noms = TOP10 if top10 else list(ACTIONS)
        lignes = []
        for obj in [0, 4, 5, 6]:
            bt_c, mp, _, an = backtest(montant, capital, stop_pct, obj, duree_max, noms)
            res = resume(bt_c, mp * montant, an) if not bt_c.empty else None
            if res:
                lignes.append({"Objectif (%)": obj, **res})
        st.session_state["comparaison"] = pd.DataFrame(lignes)

if "comparaison" in st.session_state:
    comp = st.session_state["comparaison"]
    if comp.empty:
        st.info("Aucun trade clôturé avec ces règles.")
    else:
        st.dataframe(comp, use_container_width=True, hide_index=True)


st.subheader("Comparer les durées de détention")
st.caption(
    "Avec ton stop actuel puis sans stop, pour une vente systématique après "
    f"aucune limite / 1 semaine / 2 semaines / 1 mois. L'objectif de vente et le RSI > {RSI_VENTE} restent actifs."
)
if st.button("Comparer les durées 0 / 5 / 10 / 21 jours", use_container_width=True):
    with st.spinner("Calcul en cours…"):
        noms = TOP10 if top10 else list(ACTIONS)
        lignes = []
        stops = [stop_pct, 0.0] if stop_pct > 0 else [0.0]
        for st_val in stops:
            for duree in [0, 5, 10, 21]:
                bt_c, mp, _, an = backtest(montant, capital, st_val, objectif_pct, duree, noms)
                res = resume(bt_c, mp * montant, an) if not bt_c.empty else None
                if res:
                    lignes.append(
                        {
                            "Stop (%)": st_val,
                            "Durée max (j)": duree,
                            **res,
                        }
                    )
        st.session_state["comparaison_durees"] = pd.DataFrame(lignes)

if "comparaison_durees" in st.session_state:
    comp_d = st.session_state["comparaison_durees"]
    if comp_d.empty:
        st.info("Aucun trade clôturé avec ces règles.")
    else:
        st.dataframe(comp_d, use_container_width=True, hide_index=True)


st.divider()
st.subheader(f"Rebonds passés après un RSI < {RSI_ACHAT}")
st.caption(
    f"Retrouve les épisodes où une action a passé sous un RSI de {RSI_ACHAT}, puis regarde si elle a pris "
    "le gain voulu dans le délai choisi, avant ou après avoir touché ton stop."
)
gain_voulu = st.number_input("Gain recherché (%)", min_value=1.0, max_value=50.0, value=10.0, step=1.0)
horizon = st.selectbox(
    "Délai (jours de bourse)", [5, 10, 21, 42], index=2,
    format_func=lambda j: f"{j} jours" + (" (1 semaine)" if j == 5 else " (1 mois)" if j == 21 else ""),
)
sous_mm = st.checkbox("Seulement quand le cours est sous sa moyenne à 200 jours", value=True)

if st.button("Chercher les rebonds passés", use_container_width=True):
    with st.spinner("Calcul en cours…"):
        noms = TOP10 if top10 else list(ACTIONS)
        st.session_state["rebonds"] = etude_rebonds(noms, gain_voulu, horizon, stop_pct, sous_mm)

if "rebonds" in st.session_state:
    cl, ep = st.session_state["rebonds"]
    if cl.empty:
        st.info("Aucun épisode trouvé avec ces réglages.")
    else:
        st.caption(
            "Classement par part d'épisodes où le gain voulu est atteint avant le stop. "
            "La volatilité mesure l'amplitude des mouvements, dans les deux sens."
        )
        st.dataframe(cl, use_container_width=True, hide_index=True)
        choix = st.selectbox("Voir les épisodes d'une action", cl["Action"].tolist())
        detail = ep[ep["Action"] == choix].drop(columns="Action")
        st.dataframe(detail, use_container_width=True, hide_index=True)
