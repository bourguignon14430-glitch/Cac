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
RANK_RSI = "RSI le plus bas"
RANK_DROP = "Plus forte baisse"


def compute_rsi(close, period=14):
    """RSI de Wilder (0 à 100). En dessous de 30 : survente classique."""
    delta = close.diff()
    gain = delta.clip(lower=0)
    loss = -delta.clip(upper=0)
    avg_gain = gain.ewm(alpha=1 / period, adjust=False, min_periods=period).mean()
    avg_loss = loss.ewm(alpha=1 / period, adjust=False, min_periods=period).mean()
    rs = avg_gain / avg_loss
    return 100 - 100 / (1 + rs)


def run_backtest(data, close, ok, rsi, rank_by, n, hold, lookback, drop, target, stop,
                 fee_pct, fee_eur, capital, first):
    """Stratégie de rebond. Tous les `hold` jours de bourse : parmi les valeurs qui ont
    perdu plus de `drop` sur `lookback` jours et qui remplissent les conditions `ok`
    (moyenne mobile, RSI), on garde les `n` premières selon `rank_by`. Achat à l'ouverture
    suivante, stop vérifié avant l'objectif. Le capital est réinvesti, réparti en `n`
    lignes égales ; une ligne sans signal reste en liquidités.
    Frais = forfait en euros + pourcentage. Renvoie (périodes, positions)."""
    idx = close.index
    rows, trades = [], []
    cap = float(capital)
    i0 = first
    while i0 + hold <= len(idx):
        sig = i0 - 1
        m = (close.iloc[sig] / close.iloc[sig - lookback] - 1).dropna()
        m = m[m < -drop]
        m = m[ok.iloc[sig].reindex(m.index).fillna(False).astype(bool)]
        r_sig = rsi.iloc[sig].reindex(m.index)
        key = r_sig.dropna() if rank_by == RANK_RSI else m
        chosen = list(key.nsmallest(n).index)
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
            trade_pnl = stake * (ratio - 1) - fee_buy - fee_sell
            pnl += trade_pnl
            fees += fee_buy + fee_sell
            labels.append((t, how))
            trades.append({
                "RSI": round(float(r_sig.get(t)), 1) if pd.notna(r_sig.get(t)) else None,
                "Issue": how,
                "Net %": trade_pnl / stake * 100,
            })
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
    return pd.DataFrame(rows), pd.DataFrame(trades)


def hist_rebound(d, close_s, ok_s, lookback, drop, hold, target):
    """Dans le passé de cette valeur : après une baisse > `drop` sur `lookback` jours
    (conditions `ok_s` remplies), combien de fois le cours a-t-il touché +`target`
    dans les `hold` jours suivants ? Renvoie (réussites, cas)."""
    idx = close_s.index
    d = d.reindex(idx)
    sig = ((close_s / close_s.shift(lookback) - 1) < -drop) & ok_s
    flags = sig.fillna(False).tolist()
    hits = tot = 0
    p = 0
    while p < len(flags):
        if flags[p] and p + 1 + hold <= len(idx):
            w = d.iloc[p + 1:p + 1 + hold]
            entry = w["Open"].iloc[0]
            if pd.notna(entry):
                tot += 1
                if w["High"].max() >= entry * (1 + target):
                    hits += 1
            p += hold  # évite de compter des cas qui se chevauchent
        else:
            p += 1
    return hits, tot


st.set_page_config(page_title="CAC40 v6", layout="wide")
st.title("Rebond + RSI : 2 actions sur 10")
st.caption("Outil d'aide à la décision, pas un conseil financier. "
           "Aucune règle ne peut prédire qu'une action va remonter.")

with st.sidebar:
    st.header("Paramètres")
    universe = st.multiselect("Valeurs suivies (parmi le CAC40)", TICKERS, default=DEFAULT10,
                              format_func=lambda t: f"{NAMES[t]} ({t})")
    years = st.slider("Historique testé (ans)", 1, 10, 5)
    n = st.slider("Nombre d'actions", 1, 5, 2)
    lookback = st.slider("Période de baisse (jours de bourse)", 3, 10, 5,
                         help="5 jours de bourse = 1 semaine")
    drop = st.number_input("Baisse minimale (%)", 1.0, 15.0, 3.0, step=0.5) / 100
    hold = st.slider("Durée de détention (jours de bourse)", 3, 20, 5)
    use_ma = st.checkbox("Acheter seulement au-dessus de la moyenne mobile", True)
    ma_days = st.slider("Moyenne mobile (jours)", 50, 250, 200, step=10)
    st.subheader("RSI")
    use_rsi = st.checkbox("Exiger un RSI bas (survente)", True)
    rsi_period = st.slider("Période du RSI (jours)", 5, 30, 14)
    rsi_thr = st.slider("Seuil : acheter si RSI en dessous de", 20, 60, 40,
                        help="30 = survente classique (plus strict), 50 = neutre")
    rank_by = st.radio("Classer les valeurs éligibles par", [RANK_RSI, RANK_DROP])
    st.subheader("Sortie et frais")
    target = st.number_input("Objectif de rebond (%)", 1.0, 20.0, 5.0, step=0.5) / 100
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
rsi = close.apply(lambda s: compute_rsi(s, rsi_period))
all_true = pd.DataFrame(True, index=close.index, columns=close.columns)
ok_ma = (close > sma) if use_ma else all_true
ok_rsi = (rsi < rsi_thr) if use_rsi else all_true
ok = ok_ma & ok_rsi
missing = [t for t in universe if t not in data]
if missing:
    st.warning("Sans données (ticker à vérifier) : " + ", ".join(missing))

tab1, tab2 = st.tabs(["Décision du moment", "Backtest"])

# ---------- Décision ----------
with tab1:
    chg = (close.iloc[-1] / close.iloc[-1 - lookback] - 1).dropna()
    rsi_now = rsi.iloc[-1].reindex(chg.index)
    c_drop = chg < -drop
    c_ma = ok_ma.iloc[-1].reindex(chg.index).fillna(False).astype(bool)
    c_rsi = ok_rsi.iloc[-1].reindex(chg.index).fillna(False).astype(bool)
    eligible = c_drop & c_ma & c_rsi
    key = (rsi_now if rank_by == RANK_RSI else chg)[eligible].dropna().sort_values()
    top = list(key.head(n).index)

    stake = capital / n
    if top:
        st.subheader(f"À acheter : {', '.join(NAMES.get(t, t) for t in top)}")
        st.caption(f"Mise par ligne : {stake:,.0f} €, frais aller-retour : "
                   f"{2 * (fee_eur + fee_pct * stake):.2f} € par ligne. "
                   f"Garde jusqu'à l'objectif (+{target * 100:.0f} %), le stop (−{stop * 100:.0f} %) "
                   f"ou {hold} jours de bourse.")
    else:
        st.subheader("Aucun achat : on reste en liquidités")
        st.caption("Aucune valeur ne remplit tous les critères en ce moment.")

    rows = []
    for t in chg.index:
        px = close[t].iloc[-1]
        n_ok = int(c_drop[t]) + int(c_ma[t]) + int(c_rsi[t])
        if t in top:
            decision, order = "✅ ACHETER", 0
        elif eligible[t]:
            decision, order = "🟡 Possible (hors top)", 1
        elif n_ok == 2:
            decision, order = "⏳ Attendre", 2
        else:
            decision, order = "⛔ Non", 3
        if eligible[t]:
            hits, tot = hist_rebound(data[t], close[t], ok[t], lookback, drop, hold, target)
            past = f"{hits}/{tot}" + (f" ({hits / tot * 100:.0f} %)" if tot else "")
        else:
            past = ""
        rows.append({
            "_o": order,
            "Décision": decision,
            "Action": NAMES.get(t, t),
            "Cours": round(px, 2),
            f"Var. {lookback}j %": round(chg[t] * 100, 1),
            f"RSI {rsi_period}": round(rsi_now[t], 0) if pd.notna(rsi_now[t]) else None,
            f"Écart MM{ma_days} %": round((px / sma[t].iloc[-1] - 1) * 100, 1) if pd.notna(sma[t].iloc[-1]) else None,
            "Baisse": "✓" if c_drop[t] else "✗",
            "MM": "✓" if c_ma[t] else "✗",
            "RSI ok": "✓" if c_rsi[t] else "✗",
            "Objectif": round(px * (1 + target), 2),
            "Stop": round(px * (1 - stop), 2),
            "Rebond passé": past,
        })
    table = pd.DataFrame(rows).sort_values(["_o", f"RSI {rsi_period}"]).drop(columns="_o")
    st.dataframe(table, hide_index=True, use_container_width=True)
    st.caption(
        f"Critères : baisse de plus de {drop * 100:.1f} % sur {lookback} jours"
        + (f", au-dessus de la MM{ma_days}" if use_ma else "")
        + (f", RSI{rsi_period} sous {rsi_thr}" if use_rsi else "")
        + ". « Rebond passé » : nombre de fois où la valeur a touché "
        f"+{target * 100:.0f} % en {hold} jours après un signal identique dans l'historique chargé. "
        "Peu de cas = chiffre peu fiable, et le passé ne garantit rien. "
        "Le RSI mesure la vitesse des baisses récentes : bas, la valeur est « survendue », "
        "mais elle peut continuer à baisser.")

# ---------- Backtest ----------
with tab2:
    first = max(ma_days if use_ma else 0, lookback, rsi_period * 3) + 1
    bt, trades = run_backtest(data, close, ok, rsi, rank_by, n, hold, lookback, drop,
                              target, stop, fee_pct, fee_eur, capital, first)
    if bt.empty:
        st.info("Pas assez de données pour le backtest.")
    else:
        net = bt["Net %"] / 100
        eq = bt["Capital (€)"] / capital
        dd = (eq / eq.cummax() - 1).min()
        periods = len(bt)
        ann = eq.iloc[-1] ** (252 / (hold * periods)) - 1
        issues = pd.Series([h for lst in bt["Issues"] for h in lst], dtype=object)

        c1, c2, c3 = st.columns(3)
        c1.metric("Résultat total", f"{(eq.iloc[-1] - 1) * 100:.0f} %")
        c2.metric("Capital final", f"{bt['Capital (€)'].iloc[-1]:,.0f} €")
        c3.metric("Par an (moyenne)", f"{ann * 100:.1f} %")
        c4, c5, c6 = st.columns(3)
        c4.metric("Pire baisse", f"{dd * 100:.0f} %")
        c5.metric("Positions prises", f"{len(trades)}")
        c6.metric("Frais payés", f"{bt['Frais (€)'].sum():,.0f} €")
        if len(issues):
            st.caption(
                f"Sorties : objectif {int((issues == 'objectif').sum())} "
                f"({(issues == 'objectif').mean() * 100:.0f} %), "
                f"stop {int((issues == 'stop').sum())}, "
                f"fin de période {int((issues == 'fin').sum())}. "
                f"Périodes sans position : {int((bt['Ordres'] == 0).sum())} sur {periods}.")

        # Référence : les valeurs choisies à poids égal, conservées sans rien faire
        bench = (1 + close.pct_change().mean(axis=1)).cumprod()
        base = bench.iloc[close.index.get_loc(bt["Debut"].iloc[0]) - 1]
        chart = pd.DataFrame({
            "Stratégie (€)": bt["Capital (€)"].values,
            "Référence : valeurs conservées (€)": capital * (bench.reindex(bt["Fin"]).values / base),
        }, index=pd.to_datetime(bt["Fin"]))
        st.line_chart(chart)
        st.caption(f"{periods} périodes de {hold} jours de bourse. Frais par ordre : "
                   f"{fee_eur:.2f} € + {fee_pct * 100:.2f} %. Stop vérifié avant l'objectif en cas de doute. "
                   "La référence ne tient pas compte des frais ni des dividendes. "
                   "Les valeurs choisies sont les plus grosses d'aujourd'hui : biais favorable dans le passé.")

        # Que vaut le RSI ? Résultats des positions selon le RSI à l'achat
        if not trades.empty and trades["RSI"].notna().any():
            st.subheader("Résultat des positions selon le RSI à l'achat")
            t2 = trades.dropna(subset=["RSI"]).copy()
            t2["Tranche RSI"] = pd.cut(t2["RSI"], bins=[0, 20, 30, 40, 50, 101],
                                       labels=["< 20", "20 à 30", "30 à 40", "40 à 50", "> 50"], right=False)
            g = t2.groupby("Tranche RSI", observed=True).agg(
                Positions=("Net %", "size"),
                Objectif=("Issue", lambda s: (s == "objectif").mean() * 100),
                Stop=("Issue", lambda s: (s == "stop").mean() * 100),
                Net_moyen=("Net %", "mean"),
            ).round(1).rename(columns={"Objectif": "Objectif atteint %", "Stop": "Stop touché %",
                                       "Net_moyen": "Net moyen %"})
            st.dataframe(g, use_container_width=True)
            st.caption("Net moyen = gain moyen par position après frais. Pour voir aussi les tranches "
                       "plus hautes, relève le seuil du RSI dans la barre latérale (ou décoche le filtre). "
                       "Peu de positions dans une tranche = résultat peu fiable.")

        st.dataframe(
            bt.drop(columns=["Issues"]).assign(
                Debut=lambda x: x["Debut"].dt.date, Fin=lambda x: x["Fin"].dt.date
            ).iloc[::-1],
            hide_index=True, use_container_width=True)
