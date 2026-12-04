import numpy as np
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
RANK_MOM = "Tendance la plus forte (60 jours)"
MOM_DAYS = 60
SLOPE_DAYS = 20


def compute_rsi(close, period=14):
    """RSI de Wilder (0 à 100). En dessous de 30 : survente classique ; au-dessus de 70 : surachat."""
    delta = close.diff()
    gain = delta.clip(lower=0)
    loss = -delta.clip(upper=0)
    avg_gain = gain.ewm(alpha=1 / period, adjust=False, min_periods=period).mean()
    avg_loss = loss.ewm(alpha=1 / period, adjust=False, min_periods=period).mean()
    rs = avg_gain / avg_loss
    return 100 - 100 / (1 + rs)


def run_backtest(data, close, ok_reb, ok_trend, rsi, sma_fast, mom, rank_by, n, sell_thr,
                 stop, max_days, trend_break, fee_pct, fee_eur, capital, first):
    """Simulation jour par jour avec `n` emplacements de capital égal.
    Deux types d'achat : « rebond » (`ok_reb` : RSI bas, etc.) et « tendance » (`ok_trend` :
    tendance haussière sans surachat). Achat à l'ouverture du jour suivant le signal,
    en commençant par le meilleur candidat selon `rank_by`.
    Vente à l'ouverture du jour suivant : RSI >= `sell_thr`, ou (positions « tendance »
    seulement, si `trend_break`) cours sous la moyenne courte. Vente aussi au stop
    (vérifié en séance, 0 = désactivé) ou après `max_days` jours (0 = illimité).
    Le produit d'une vente revient à son emplacement. Frais = forfait + pourcentage.
    Renvoie (positions, courbe du capital, frais totaux)."""
    idx = close.index
    cols = list(close.columns)
    ohlc = {t: data[t].reindex(idx).ffill() for t in cols}
    O = {t: ohlc[t]["Open"].to_numpy() for t in cols}
    L = {t: ohlc[t]["Low"].to_numpy() for t in cols}
    C = {t: ohlc[t]["Close"].to_numpy() for t in cols}
    R = {t: rsi[t].to_numpy() for t in cols}
    SMF = {t: sma_fast[t].to_numpy() for t in cols}
    M = {t: mom[t].to_numpy() for t in cols}
    OKR = {t: ok_reb[t].to_numpy(dtype=bool) for t in cols}
    OKT = {t: ok_trend[t].to_numpy(dtype=bool) for t in cols}

    def rank_key(t, i):
        return R[t][i] if rank_by == RANK_RSI else -M[t][i]

    cash = [capital / n] * n
    pos = [None] * n
    trades = []
    fees_acc = [0.0]

    def sell(s, px, d, reason):
        p = pos[s]
        gross = p["invest"] * px / p["entry"]
        fee_sell = fee_eur + fee_pct * gross
        cash[s] = gross - fee_sell
        fees_acc[0] += fee_sell
        r_out = R[p["t"]][d]
        trades.append({
            "Action": p["t"],
            "Type": p["type"],
            "Achat": idx[p["d0"]],
            "Vente": idx[d],
            "Prix achat": round(p["entry"], 2),
            "Prix vente": round(px, 2),
            "Jours": p["days"],
            "RSI achat": p["rsi_in"],
            "RSI vente": round(float(r_out), 1) if not np.isnan(r_out) else None,
            "Raison": reason,
            "Net %": (cash[s] / p["cash_in"] - 1) * 100,
            "Frais (€)": round(p["fee_buy"] + fee_sell, 2),
        })
        pos[s] = None

    dates, cap_series, inv_series = [], [], []
    for d in range(first, len(idx)):
        # 1. Ventes décidées la veille, exécutées à l'ouverture
        for s in range(n):
            p = pos[s]
            if p is not None and p["sell_open"] and not np.isnan(O[p["t"]][d]):
                sell(s, O[p["t"]][d], d, p["why"])
        # 2. Achats décidés la veille, exécutés à l'ouverture
        free = [s for s in range(n) if pos[s] is None]
        if free:
            held = {p["t"] for p in pos if p is not None}
            sig = d - 1
            cand = [t for t in cols
                    if t not in held and (OKR[t][sig] or OKT[t][sig])
                    and not np.isnan(rank_key(t, sig)) and not np.isnan(O[t][d])]
            cand.sort(key=lambda t: rank_key(t, sig))
            for s, t in zip(free, cand):
                cash_in = cash[s]
                invest = (cash_in - fee_eur) / (1 + fee_pct)
                if invest <= 0:
                    continue
                fee_buy = cash_in - invest
                fees_acc[0] += fee_buy
                pos[s] = {"t": t, "d0": d, "entry": O[t][d], "invest": invest, "cash_in": cash_in,
                          "fee_buy": fee_buy, "days": 0, "sell_open": False, "why": "",
                          "type": "rebond" if OKR[t][sig] else "tendance",
                          "rsi_in": round(float(R[t][sig]), 1) if not np.isnan(R[t][sig]) else None}
                cash[s] = 0.0
        # 3. Contrôles en séance et à la clôture
        for s in range(n):
            p = pos[s]
            if p is None:
                continue
            t = p["t"]
            p["days"] += 1
            stop_px = p["entry"] * (1 - stop)
            if stop > 0 and not np.isnan(L[t][d]) and L[t][d] <= stop_px:
                px = min(stop_px, O[t][d]) if not np.isnan(O[t][d]) else stop_px
                sell(s, px, d, "stop")
            elif max_days > 0 and p["days"] >= max_days:
                sell(s, C[t][d], d, "durée max")
            elif not np.isnan(R[t][d]) and R[t][d] >= sell_thr:
                p["sell_open"], p["why"] = True, "RSI"
            elif (trend_break and p["type"] == "tendance" and not np.isnan(SMF[t][d])
                  and not np.isnan(C[t][d]) and C[t][d] < SMF[t][d]):
                p["sell_open"], p["why"] = True, "tendance cassée"
        # 4. Valeur du capital à la clôture
        invested = sum(p["invest"] * C[p["t"]][d] / p["entry"] for p in pos if p is not None)
        dates.append(idx[d])
        cap_series.append(sum(cash) + invested)
        inv_series.append(invested)

    # Positions encore ouvertes à la fin : vendues au dernier cours (avec frais)
    last = len(idx) - 1
    for s in range(n):
        if pos[s] is not None:
            sell(s, C[pos[s]["t"]][last], last, "en cours")
    if cap_series:
        cap_series[-1] = sum(cash)
    curve = pd.DataFrame({"Capital": cap_series, "Investi": inv_series}, index=dates)
    return pd.DataFrame(trades), curve, fees_acc[0]


st.set_page_config(page_title="CAC40 v8", layout="wide")
st.title("Rebond RSI + tendance haussière")
st.caption("Outil d'aide à la décision, pas un conseil financier. "
           "Une tendance passée ne garantit pas la suite : elle peut s'inverser à tout moment.")

with st.sidebar:
    st.header("Paramètres")
    universe = st.multiselect("Valeurs suivies (parmi le CAC40)", TICKERS, default=DEFAULT10,
                              format_func=lambda t: f"{NAMES[t]} ({t})")
    years = st.slider("Historique testé (ans)", 1, 10, 5)
    n = st.slider("Nombre de positions en même temps", 1, 5, 2)
    rank_by = st.radio("Classer les candidats par", [RANK_RSI, RANK_MOM])
    st.subheader("Achat sur rebond (RSI bas)")
    rsi_period = st.slider("Période du RSI (jours)", 5, 30, 14)
    buy_thr = st.slider("Acheter si RSI en dessous de", 20, 60, 40)
    use_ma = st.checkbox("Seulement au-dessus de la moyenne longue", True)
    ma_days = st.slider("Moyenne longue (jours)", 50, 250, 200, step=10)
    use_drop = st.checkbox("Exiger aussi une baisse récente", False)
    lookback = st.slider("Période de baisse (jours de bourse)", 3, 10, 5)
    drop = st.number_input("Baisse minimale (%)", 1.0, 15.0, 3.0, step=0.5) / 100
    st.subheader("Achat en tendance haussière")
    use_trend = st.checkbox("Acheter aussi les actions en tendance haussière", True,
                            help="Cours au-dessus de la moyenne courte, elle-même au-dessus de la moyenne "
                                 "longue et orientée à la hausse.")
    fast_days = st.slider("Moyenne courte (jours)", 20, 100, 50, step=5)
    trend_rsi_max = st.slider("En tendance : acheter si RSI en dessous de", 45, 70, 60,
                              help="Évite d'acheter une action déjà trop montée.")
    trend_break = st.checkbox("Vendre une position « tendance » si le cours repasse sous la moyenne courte", True)
    st.subheader("Vente, protections et frais")
    sell_thr = st.slider("Vendre quand RSI atteint ou dépasse", 55, 90, 70)
    stop = st.number_input("Stop-loss (%) (0 = aucun)", 0.0, 30.0, 6.0, step=0.5) / 100
    max_days = st.number_input("Durée maximale (jours de bourse) (0 = illimitée)", 0, 250, 60, step=5)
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
sma_fast = close.rolling(fast_days).mean()
rsi = close.apply(lambda s: compute_rsi(s, rsi_period))
chg = close / close.shift(lookback) - 1
mom = close / close.shift(MOM_DAYS) - 1
all_true = pd.DataFrame(True, index=close.index, columns=close.columns)
all_false = ~all_true

ok_rsi = rsi < buy_thr
ok_ma = (close > sma) if use_ma else all_true
ok_drop = (chg < -drop) if use_drop else all_true
ok_reb = ok_rsi & ok_ma & ok_drop

trend_up = (close > sma_fast) & (sma_fast > sma) & (sma_fast > sma_fast.shift(SLOPE_DAYS))
ok_trend = (trend_up & (rsi < trend_rsi_max)) if use_trend else all_false

missing = [t for t in universe if t not in data]
if missing:
    st.warning("Sans données (ticker à vérifier) : " + ", ".join(missing))

tab1, tab2 = st.tabs(["Décision du moment", "Backtest"])

# ---------- Décision ----------
with tab1:
    names_in = list(close.columns)
    held_reb = st.multiselect("Détenues, achetées sur rebond", names_in,
                              format_func=lambda t: NAMES.get(t, t))
    held_trend = st.multiselect("Détenues, achetées sur tendance", [t for t in names_in if t not in held_reb],
                                format_func=lambda t: NAMES.get(t, t))
    held = held_reb + held_trend

    r_now = rsi.iloc[-1]
    m_now = mom.iloc[-1]
    px_now = close.iloc[-1]
    fast_now = sma_fast.iloc[-1]
    c_reb = ok_reb.iloc[-1].fillna(False).astype(bool)
    c_trend = ok_trend.iloc[-1].fillna(False).astype(bool)
    t_up = trend_up.iloc[-1].fillna(False).astype(bool)

    key_now = r_now if rank_by == RANK_RSI else -m_now
    pool = [t for t in names_in if t not in held and (c_reb[t] or c_trend[t]) and pd.notna(key_now[t])]
    pool.sort(key=lambda t: key_now[t])
    free_slots = max(0, n - len(held))
    to_buy = pool[:free_slots]

    to_sell = {}
    for t in held:
        if pd.notna(r_now[t]) and r_now[t] >= sell_thr:
            to_sell[t] = "RSI"
        elif (t in held_trend and trend_break and pd.notna(fast_now[t]) and px_now[t] < fast_now[t]):
            to_sell[t] = "tendance cassée"

    if to_sell:
        st.subheader("À vendre : " + ", ".join(f"{NAMES.get(t, t)} ({w})" for t, w in to_sell.items()))
    if to_buy:
        st.subheader("À acheter : " + ", ".join(
            f"{NAMES.get(t, t)} ({'rebond' if c_reb[t] else 'tendance'})" for t in to_buy))
        st.caption(f"Mise par position : {capital / n:,.0f} €, frais aller-retour : "
                   f"{2 * (fee_eur + fee_pct * capital / n):.2f} €.")
    if not to_sell and not to_buy:
        st.subheader("Rien à faire aujourd'hui")
        st.caption("Aucun achat ni vente selon les critères.")

    rows = []
    for t in names_in:
        if t in to_sell:
            decision, order = f"🔴 VENDRE ({to_sell[t]})", 0
        elif t in held:
            decision, order = "🟢 Garder", 4
        elif t in to_buy:
            decision, order = "✅ ACHETER", 1
        elif c_reb[t] or c_trend[t]:
            decision, order = "🟡 Possible (plus de place)" if free_slots == 0 else "🟡 Possible", 2
        elif use_trend and t_up[t]:
            decision, order = "⏳ Tendance haussière, RSI trop haut", 3
        else:
            decision, order = "⛔ Non", 5
        kind = "Rebond" if c_reb[t] else ("Tendance" if c_trend[t] else "–")
        rows.append({
            "_o": order,
            "Décision": decision,
            "Signal": kind,
            "Action": NAMES.get(t, t),
            "Cours": round(px_now[t], 2),
            f"RSI {rsi_period}": round(r_now[t], 0) if pd.notna(r_now[t]) else None,
            f"Var. {MOM_DAYS}j %": round(m_now[t] * 100, 1) if pd.notna(m_now[t]) else None,
            "Tendance haussière": "✓" if t_up[t] else "✗",
        })
    table = pd.DataFrame(rows).sort_values(["_o", f"RSI {rsi_period}"]).drop(columns="_o")
    st.dataframe(table, hide_index=True, use_container_width=True)
    st.caption(
        f"Rebond : RSI{rsi_period} sous {buy_thr}"
        + (f", au-dessus de la MM{ma_days}" if use_ma else "")
        + (f", baisse de plus de {drop * 100:.1f} % sur {lookback} jours" if use_drop else "")
        + (f". Tendance : cours > MM{fast_days} > MM{ma_days}, MM{fast_days} en hausse, RSI sous {trend_rsi_max}"
           if use_trend else "")
        + f". Vente : RSI à {sell_thr} ou plus"
        + (f", ou cours sous la MM{fast_days} pour une position « tendance »" if (use_trend and trend_break) else "")
        + (f", ou stop à −{stop * 100:.0f} % du prix d'achat" if stop > 0 else "")
        + (f", ou après {max_days} jours de bourse" if max_days > 0 else "")
        + ". Les indicateurs se calculent sur la clôture : regarde après la clôture et passe l'ordre "
        "pour le lendemain matin. Le stop se place toi-même chez ton courtier.")

# ---------- Backtest ----------
with tab2:
    need = [rsi_period * 3, MOM_DAYS]
    if use_ma or use_trend:
        need.append(ma_days)
    if use_trend:
        need.append(fast_days + SLOPE_DAYS)
    if use_drop:
        need.append(lookback)
    first = max(need) + 1
    trades, curve, fees_total = run_backtest(
        data, close, ok_reb, ok_trend, rsi, sma_fast, mom, rank_by, n, sell_thr,
        stop, max_days, trend_break, fee_pct, fee_eur, capital, first)
    if curve.empty:
        st.info("Pas assez de données pour le backtest.")
    else:
        eq = curve["Capital"] / capital
        dd = (eq / eq.cummax() - 1).min()
        years_run = len(curve) / 252
        ann = eq.iloc[-1] ** (1 / years_run) - 1 if years_run > 0 else 0.0
        exposure = (curve["Investi"] / curve["Capital"]).mean()

        c1, c2, c3 = st.columns(3)
        c1.metric("Résultat total", f"{(eq.iloc[-1] - 1) * 100:.0f} %")
        c2.metric("Capital final", f"{curve['Capital'].iloc[-1]:,.0f} €")
        c3.metric("Par an (moyenne)", f"{ann * 100:.1f} %")
        c4, c5, c6 = st.columns(3)
        c4.metric("Pire baisse", f"{dd * 100:.0f} %")
        c5.metric("Positions prises", f"{len(trades)}")
        c6.metric("Frais payés", f"{fees_total:,.0f} €")

        if trades.empty:
            st.info("Aucune position prise avec ces réglages : relève un seuil du RSI ou retire un filtre.")
        else:
            net = trades["Net %"]
            reasons = trades["Raison"].value_counts()
            st.caption(
                f"Positions gagnantes : {(net > 0).mean() * 100:.0f} %. Gain net moyen par position : "
                f"{net.mean():.1f} %. Durée moyenne : {trades['Jours'].mean():.0f} jours de bourse. "
                f"Capital investi en moyenne : {exposure * 100:.0f} %. "
                "Sorties : " + ", ".join(f"{k} {v}" for k, v in reasons.items()) + ".")

        # Référence : les valeurs choisies à poids égal, conservées sans rien faire
        bench = (1 + close.pct_change().mean(axis=1)).cumprod()
        base = bench.iloc[close.index.get_loc(curve.index[0]) - 1]
        chart = pd.DataFrame({
            "Stratégie (€)": curve["Capital"].values,
            "Référence : valeurs conservées (€)": capital * (bench.reindex(curve.index).values / base),
        }, index=curve.index)
        st.line_chart(chart)
        st.caption(f"Frais par ordre : {fee_eur:.2f} € + {fee_pct * 100:.2f} %. "
                   "Achats et ventes à l'ouverture du lendemain du signal. Le stop est vérifié en séance. "
                   "La référence ne tient pas compte des frais ni des dividendes. "
                   "Les valeurs choisies sont les plus grosses d'aujourd'hui : biais favorable dans le passé.")

        if not trades.empty:
            st.subheader("Résultats par type d'achat")
            by = trades.groupby("Type").agg(
                Positions=("Net %", "size"),
                Gagnantes=("Net %", lambda s: (s > 0).mean() * 100),
                Net_moyen=("Net %", "mean"),
                Jours=("Jours", "mean"),
            ).round(1).rename(columns={"Gagnantes": "Gagnantes %", "Net_moyen": "Net moyen %",
                                       "Jours": "Durée moy. (jours)"})
            st.dataframe(by, use_container_width=True)
            st.caption("Compare « rebond » et « tendance » : si un type perd de l'argent après frais, "
                       "tu peux le désactiver. Peu de positions = résultat peu fiable.")

            show = trades.copy()
            show["Net %"] = show["Net %"].round(1)
            show["Achat"] = show["Achat"].dt.date
            show["Vente"] = show["Vente"].dt.date
            show["Action"] = show["Action"].map(lambda t: NAMES.get(t, t))
            st.dataframe(show.iloc[::-1], hide_index=True, use_container_width=True)
