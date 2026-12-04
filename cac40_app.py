import pandas as pd
import streamlit as st
import yfinance as yf

# Composition du CAC40 à vérifier de temps en temps (elle change).
TICKERS = [
    "AI.PA", "AIR.PA", "ALO.PA", "MT.AS", "CS.PA", "BNP.PA", "EN.PA", "CAP.PA",
    "CA.PA", "ACA.PA", "BN.PA", "DSY.PA", "EDEN.PA", "ENGI.PA", "EL.PA", "ERF.PA",
    "RMS.PA", "KER.PA", "OR.PA", "LR.PA", "MC.PA", "ML.PA", "ORA.PA", "RI.PA",
    "PUB.PA", "RNO.PA", "SAF.PA", "SGO.PA", "SAN.PA", "SU.PA", "GLE.PA", "STLAP.PA",
    "STMPA.PA", "TEP.PA", "HO.PA", "TTE.PA", "URW.PA", "VIE.PA", "DG.PA", "WLN.PA",
]

NAMES = {
    "AI.PA": "Air Liquide", "AIR.PA": "Airbus", "ALO.PA": "Alstom", "MT.AS": "ArcelorMittal",
    "CS.PA": "AXA", "BNP.PA": "BNP Paribas", "EN.PA": "Bouygues", "CAP.PA": "Capgemini",
    "CA.PA": "Carrefour", "ACA.PA": "Crédit Agricole", "BN.PA": "Danone", "DSY.PA": "Dassault Systèmes",
    "EDEN.PA": "Edenred", "ENGI.PA": "Engie", "EL.PA": "EssilorLuxottica", "ERF.PA": "Eurofins",
    "RMS.PA": "Hermès", "KER.PA": "Kering", "OR.PA": "L'Oréal", "LR.PA": "Legrand",
    "MC.PA": "LVMH", "ML.PA": "Michelin", "ORA.PA": "Orange", "RI.PA": "Pernod Ricard",
    "PUB.PA": "Publicis", "RNO.PA": "Renault", "SAF.PA": "Safran", "SGO.PA": "Saint-Gobain",
    "SAN.PA": "Sanofi", "SU.PA": "Schneider Electric", "GLE.PA": "Société Générale",
    "STLAP.PA": "Stellantis", "STMPA.PA": "STMicroelectronics", "TEP.PA": "Teleperformance",
    "HO.PA": "Thales", "TTE.PA": "TotalEnergies", "URW.PA": "Unibail-Rodamco-Westfield",
    "VIE.PA": "Veolia", "DG.PA": "Vinci", "WLN.PA": "Worldline",
}
# Les 10 grosses capitalisations (à ajuster dans la barre latérale).
DEFAULT10 = ["MC.PA", "RMS.PA", "TTE.PA", "SAN.PA", "SU.PA",
             "AIR.PA", "SAF.PA", "OR.PA", "AI.PA", "EL.PA"]


def run_backtest(data, close, ok, n, hold, lookback, target, stop,
                 fee_pct, fee_eur, capital, first):
    """Un trade tous les `hold` jours de bourse. Achat à l'ouverture, stop vérifié
    avant l'objectif. Le capital est réinvesti à chaque période (en euros), réparti
    en `n` lignes égales. Une ligne sans signal reste en liquidités.
    Frais par ordre = forfait en euros + pourcentage du montant."""
    idx = close.index
    rows = []
    cap = float(capital)
    i0 = first
    while i0 + hold <= len(idx):
        sig = i0 - 1
        m = (close.iloc[sig] / close.iloc[sig - lookback] - 1).dropna()
        m = m[ok.iloc[sig].reindex(m.index).fillna(False).astype(bool)]
        chosen = list(m.nlargest(n).index)
        days = list(idx[i0:i0 + hold])
        stake = cap / n
        pnl, fees, labels = 0.0, 0.0, []
        for t in chosen:
            d = data[t].reindex(days).dropna(subset=["Open", "High", "Low", "Close"])
            if d.empty:
                continue
            entry = d["Open"].iloc[0]
            exit_px, how = d["Close"].iloc[-1], "fin"
            for _, r in d.iterrows():
                if r["Low"] <= entry * (1 - stop):
                    exit_px, how = entry * (1 - stop), "stop"
                    break
                if r["High"] >= entry * (1 + target):
                    exit_px, how = entry * (1 + target), "objectif"
                    break
            ratio = exit_px / entry
            fee_buy = fee_eur + fee_pct * stake
            fee_sell = fee_eur + fee_pct * stake * ratio
            pnl += stake * (ratio - 1) - fee_buy - fee_sell
            fees += fee_buy + fee_sell
            labels.append((t, how))
        net = pnl / cap
        cap += pnl
        rows.append({
            "Debut": days[0],
            "Fin": days[-1],
            "Actions": ", ".join(f"{t} ({h})" for t, h in labels) if labels else "aucune (liquidités)",
            "Net %": round(net * 100, 2),
            "Frais (€)": round(fees, 2),
            "Capital (€)": round(cap, 2),
            "Ordres": len(labels) * 2,
            "Issues": [h for _, h in labels],
        })
        i0 += hold
    return pd.DataFrame(rows)


st.set_page_config(page_title="CAC40 v3", layout="wide")
st.title("Sélection tous les 15 jours")
st.caption("Outil d'aide à la décision, pas un conseil financier. "
           "Les performances passées ne garantissent rien.")

with st.sidebar:
    st.header("Paramètres")
    universe = st.multiselect("Valeurs suivies (parmi le CAC40)", TICKERS, default=DEFAULT10,
                              format_func=lambda t: f"{NAMES[t]} ({t})")
    years = st.slider("Historique testé (ans)", 1, 10, 5)
    n = st.slider("Nombre d'actions", 1, 5, 3)
    hold = st.slider("Durée de détention (jours de bourse)", 5, 40, 10,
                     help="10 jours de bourse = environ 15 jours calendaires")
    lookback = st.slider("Momentum (jours de bourse)", 5, 60, 20)
    use_ma = st.checkbox("Acheter seulement au-dessus de la moyenne mobile", True)
    ma_days = st.slider("Moyenne mobile (jours)", 50, 250, 200, step=10)
    target = st.number_input("Objectif (%)", 1.0, 20.0, 3.0, step=0.5) / 100
    stop = st.number_input("Stop-loss (%)", 0.5, 20.0, 6.0, step=0.5) / 100
    fee_eur = st.number_input("Frais fixes par ordre (€)", 0.0, 50.0, 1.9, step=0.1)
    fee_pct = st.number_input("Frais en % par ordre", 0.0, 2.0, 0.0, step=0.05) / 100
    capital = st.number_input("Capital (€)", 100, 1_000_000, 5000, step=500)


if len(universe) < max(n, 2):
    st.error(f"Choisis au moins {max(n, 2)} valeurs dans la barre latérale.")
    st.stop()


@st.cache_data(ttl=3600, show_spinner="Téléchargement des cours...")
def load(years, universe):
    start = (pd.Timestamp.today() - pd.Timedelta(days=int(years * 365 + 330))).strftime("%Y-%m-%d")
    raw = yf.download(list(universe), start=start, auto_adjust=True,
                      group_by="ticker", progress=False, threads=True)
    data = {}
    for t in universe:
        if t in raw.columns.get_level_values(0):
            d = raw[t].dropna(how="all")
            if len(d) > 60:
                if d.index.tz is not None:
                    d.index = d.index.tz_localize(None)
                data[t] = d
    return data


data = load(years, tuple(universe))
if not data:
    st.error("Aucune donnée reçue de Yahoo Finance. Réessaie plus tard.")
    st.stop()

close = pd.DataFrame({t: d["Close"] for t, d in data.items()})
sma = close.rolling(ma_days).mean()
ok = (close > sma) if use_ma else (close == close)
missing = [t for t in universe if t not in data]
if missing:
    st.warning("Sans données (ticker à vérifier) : " + ", ".join(missing))

tab1, tab2 = st.tabs(["Signal du moment", "Backtest"])

# ---------- Signal ----------
with tab1:
    mom = (close.iloc[-1] / close.iloc[-1 - lookback] - 1).dropna()
    elig = mom[ok.iloc[-1].reindex(mom.index).fillna(False).astype(bool)]
    picks = elig.nlargest(n)
    st.subheader(f"Sélection (top {n} parmi les valeurs éligibles)")
    if len(picks) == 0:
        st.info("Aucune valeur ne remplit les conditions : on reste en liquidités.")
    else:
        if len(picks) < n:
            st.info(f"Seulement {len(picks)} valeur(s) éligible(s) : le reste de la mise reste en liquidités.")
        stake = capital / n
        rows = []
        for t in picks.index:
            px = close[t].iloc[-1]
            rows.append({
                "Action": t,
                "Dernier cours": round(px, 2),
                "Momentum %": round(picks[t] * 100, 1),
                "Prix objectif": round(px * (1 + target), 2),
                "Prix stop": round(px * (1 - stop), 2),
                "Mise (€)": round(stake),
                "Frais A/R (€)": round(2 * (fee_eur + fee_pct * stake), 2),
            })
        st.dataframe(pd.DataFrame(rows), hide_index=True, use_container_width=True)
        st.caption(f"Garde ces positions jusqu'à l'objectif, le stop, ou {hold} jours de bourse. "
                   "Tu passes les ordres toi-même sur ton PEA. Cours de la dernière clôture.")

    st.subheader("Classement des valeurs")
    rank = pd.DataFrame({
        "Cours": close.iloc[-1].round(2),
        f"Momentum {lookback}j %": (mom * 100).round(1),
        f"Écart à la MM{ma_days} %": ((close.iloc[-1] / sma.iloc[-1] - 1) * 100).round(1),
        "Éligible": ok.iloc[-1].map({True: "oui", False: "non"}),
    }).sort_values(f"Momentum {lookback}j %", ascending=False)
    st.dataframe(rank, use_container_width=True)

# ---------- Backtest ----------
with tab2:
    first = (ma_days if use_ma else 0)
    first = max(first, lookback) + 1
    bt = run_backtest(data, close, ok, n, hold, lookback, target, stop,
                      fee_pct, fee_eur, capital, first)
    if bt.empty:
        st.info("Pas assez de données pour le backtest (essaie plus d'historique ou moins de contraintes).")
    else:
        net = bt["Net %"] / 100
        eq = bt["Capital (€)"] / capital
        dd = (eq / eq.cummax() - 1).min()
        periods = len(bt)
        ann = eq.iloc[-1] ** (252 / (hold * periods)) - 1
        issues = pd.Series([h for lst in bt["Issues"] for h in lst])

        c1, c2, c3 = st.columns(3)
        c1.metric("Résultat total", f"{(eq.iloc[-1] - 1) * 100:.0f} %")
        c2.metric("Capital final", f"{bt['Capital (€)'].iloc[-1]:,.0f} €")
        c3.metric("Par an (moyenne)", f"{ann * 100:.1f} %")
        c4, c5, c6 = st.columns(3)
        c4.metric("Pire baisse", f"{dd * 100:.0f} %")
        c5.metric("Périodes gagnantes", f"{(net > 0).mean() * 100:.0f} %")
        c6.metric("Frais payés", f"{bt['Frais (€)'].sum():,.0f} €")
        if len(issues):
            st.caption(
                f"{int(bt['Ordres'].sum())} ordres. Sorties : objectif {int((issues == 'objectif').sum())}, "
                f"stop {int((issues == 'stop').sum())}, "
                f"fin de période {int((issues == 'fin').sum())}.")

        # Référence : les valeurs choisies à poids égal, conservées sans rien faire
        bench = (1 + close.pct_change().mean(axis=1)).cumprod()
        base = bench.iloc[close.index.get_loc(bt["Debut"].iloc[0]) - 1]
        chart = pd.DataFrame({
            "Stratégie (€)": bt["Capital (€)"].values,
            "Référence : valeurs choisies conservées (€)": capital * (bench.reindex(bt["Fin"]).values / base),
        }, index=pd.to_datetime(bt["Fin"]))
        st.line_chart(chart)
        st.caption(f"{periods} périodes de {hold} jours de bourse. Frais par ordre : "
                   f"{fee_eur:.2f} € + {fee_pct * 100:.2f} %. Stop vérifié avant l'objectif en cas de doute. "
                   "La référence (les valeurs choisies, à poids égal) ne tient pas compte des frais ni des dividendes.")
        st.dataframe(
            bt.drop(columns=["Issues"]).assign(
                Debut=lambda x: x["Debut"].dt.date, Fin=lambda x: x["Fin"].dt.date
            ).iloc[::-1],
            hide_index=True, use_container_width=True)
