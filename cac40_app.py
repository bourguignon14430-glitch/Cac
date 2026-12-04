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

st.set_page_config(page_title="CAC40 hebdo", layout="wide")
st.title("CAC40 : 3 actions par semaine")
st.caption("Outil d'aide à la décision, pas un conseil financier. Les performances passées ne garantissent rien.")

with st.sidebar:
    st.header("Paramètres")
    years = st.slider("Historique (ans)", 1, 10, 5)
    n = st.slider("Nombre d'actions", 1, 5, 3)
    lookback = st.slider("Momentum (jours de bourse)", 5, 60, 20)
    target = st.number_input("Objectif (%)", 1.0, 20.0, 5.0, step=0.5) / 100
    stop = st.number_input("Stop-loss (%)", 0.5, 20.0, 3.0, step=0.5) / 100
    fee = st.number_input("Frais par ordre (%)", 0.0, 2.0, 0.5, step=0.05) / 100
    capital = st.number_input("Capital (€)", 100, 1_000_000, 5000, step=500)


@st.cache_data(ttl=3600, show_spinner="Téléchargement des cours...")
def load(years):
    raw = yf.download(TICKERS, period=f"{years}y", auto_adjust=True,
                      group_by="ticker", progress=False, threads=True)
    data = {}
    for t in TICKERS:
        if t in raw.columns.get_level_values(0):
            d = raw[t].dropna(how="all")
            if len(d) > 60:
                if d.index.tz is not None:
                    d.index = d.index.tz_localize(None)
                data[t] = d
    return data


data = load(years)
if not data:
    st.error("Aucune donnée reçue de Yahoo Finance. Réessaie plus tard.")
    st.stop()

close = pd.DataFrame({t: d["Close"] for t, d in data.items()})
missing = [t for t in TICKERS if t not in data]
if missing:
    st.warning("Sans données (ticker à vérifier) : " + ", ".join(missing))

tab1, tab2 = st.tabs(["Signal de la semaine", "Backtest"])

# ---------- Signal ----------
with tab1:
    mom = (close.iloc[-1] / close.iloc[-1 - lookback] - 1).dropna()
    week = close.pct_change(5).iloc[-1]
    picks = mom.nlargest(n)
    st.subheader(f"Top {n} (momentum sur {lookback} jours)")
    rows = []
    for t in picks.index:
        px = close[t].iloc[-1]
        rows.append({
            "Action": t,
            "Dernier cours": round(px, 2),
            "Momentum %": round(picks[t] * 100, 1),
            "Prix objectif": round(px * (1 + target), 2),
            "Prix stop": round(px * (1 - stop), 2),
            "Mise (€)": round(capital / n),
        })
    st.dataframe(pd.DataFrame(rows), hide_index=True, use_container_width=True)
    st.caption("Tu passes les ordres toi-même sur ton PEA. Cours de clôture de la dernière séance.")

    st.subheader("Classement des 40 valeurs")
    rank = pd.DataFrame({
        "Cours": close.iloc[-1].round(2),
        "Var. 1 semaine %": (week * 100).round(1),
        f"Momentum {lookback}j %": (mom * 100).round(1),
    }).sort_values(f"Momentum {lookback}j %", ascending=False)
    st.dataframe(rank, use_container_width=True)

# ---------- Backtest ----------
with tab2:
    idx = close.index
    result = []
    for _, g in idx.to_series().groupby(idx.to_period("W")):
        days = list(g.index)
        i0 = idx.get_loc(days[0])
        if i0 <= lookback:
            continue
        m = (close.iloc[i0 - 1] / close.iloc[i0 - 1 - lookback] - 1).dropna()
        chosen = m.nlargest(n).index
        rets, labels = [], []
        for t in chosen:
            d = data[t].reindex(days).dropna(subset=["Open", "High", "Low", "Close"])
            if d.empty:
                continue
            entry = d["Open"].iloc[0]
            exit_px, how = d["Close"].iloc[-1], "vendredi"
            for _, r in d.iterrows():
                if r["Low"] <= entry * (1 - stop):
                    exit_px, how = entry * (1 - stop), "stop"
                    break
                if r["High"] >= entry * (1 + target):
                    exit_px, how = entry * (1 + target), "objectif"
                    break
            rets.append((exit_px / entry) * (1 - fee) / (1 + fee) - 1)
            labels.append(f"{t} ({how})")
        if rets:
            result.append({"Semaine": days[0].date(), "Actions": ", ".join(labels),
                           "Net %": round(sum(rets) / len(rets) * 100, 2)})

    if not result:
        st.info("Pas assez de données pour le backtest.")
    else:
        bt = pd.DataFrame(result)
        net = bt["Net %"] / 100
        eq = (1 + net).cumprod()
        dd = (eq / eq.cummax() - 1).min()
        weeks = len(bt)
        c1, c2, c3 = st.columns(3)
        c1.metric("Résultat total", f"{(eq.iloc[-1] - 1) * 100:.0f} %")
        c2.metric("Capital final", f"{capital * eq.iloc[-1]:,.0f} €")
        c3.metric("Pire baisse", f"{dd * 100:.0f} %")
        c4, c5, c6 = st.columns(3)
        c4.metric("Gain moyen / semaine", f"{net.mean() * 100:.2f} %")
        c5.metric("Semaines gagnantes", f"{(net > 0).mean() * 100:.0f} %")
        c6.metric(f"Semaines >= +{target * 100:.0f} %", f"{(net >= target).mean() * 100:.0f} %")
        st.line_chart(pd.Series(capital * eq.values, index=pd.to_datetime(bt["Semaine"]), name="Capital (€)"))
        st.caption(f"{weeks} semaines testées, frais {fee * 100:.2f} % par ordre inclus "
                   "(achat + vente), stop vérifié avant l'objectif en cas de doute.")
        st.dataframe(bt.iloc[::-1], hide_index=True, use_container_width=True)
