"""
Analyse complète : produit les figures du chapitre 6 et resultats.json.
Lancer depuis le dossier moteur/ :  python3 analyse.py
"""
import json
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
from courbes import *

BLEU, ORANGE, GRIS, VERT, ROUGE = "#1f4e8c", "#e67e22", "#6e6e6e", "#2e8b57", "#b03a2e"
plt.rcParams.update({"font.size": 10, "axes.spines.top": False, "axes.spines.right": False,
                     "axes.grid": True, "grid.alpha": .3, "savefig.dpi": 200})
FIG = "../figures/"
res = {}
pc = lambda x: 100 * np.asarray(x)

# =====================================================================
# A. Bank Al-Maghrib : données de marché brutes
# =====================================================================
bam, date_bam = charger_bam("../data/bam_taux_reference_2026-10-30.csv")
res["bam_date"] = str(date_bam)
res["bam_points"] = [{"echeance": str(r.echeance), "maturite": round(r.maturite, 3), "taux": round(100 * r.taux, 3)}
                     for r in bam.itertuples()]
t = np.linspace(0.05, 30, 600)

# ---- méthodes directes
directes = {m: courbe_directe(bam, interpolation=m) for m in ("lineaire", "logB", "spline")}
noms_dir = {"lineaire": "Linéaire sur les taux", "logB": "Linéaire sur ln B", "spline": "Spline cubique"}
res["bam_pair_annuels"] = np.round(pc(directes["lineaire"]["pair"]), 4).tolist()
res["bam_zc_annuels_actu"] = np.round(pc(cont_vers_actu(-np.log(directes["lineaire"]["noeuds_B"][-30:]) /
                                                        np.arange(1, 31))), 4).tolist()
# ---- méthodes indirectes
ns = ajuster_sur_prix(bam, "ns"); sv = ajuster_sur_prix(bam, "sv")
methodes = {**{noms_dir[m]: c for m, c in directes.items()}, "Nelson--Siegel": ns, "Svensson": sv}
res["bam_ns_params"] = ns["params"].round(6).tolist(); res["bam_sv_params"] = sv["params"].round(6).tolist()

# ---- erreurs de repricing (pb) et régularité des forwards
tab = {}
for nom, c in methodes.items():
    e = erreurs_repricing(bam, c["B"])
    tg = np.linspace(0.1, 30, 300)                                          # même grille que l'application web
    f = forward_instantane(c["R"], tg)
    rugosite = np.sqrt(np.mean(np.diff(f, 2) ** 2)) / (tg[1] - tg[0]) ** 2  # norme de f''
    saut = np.max(np.abs(np.diff(f))) * 1e4                                # plus gros saut entre 2 points (pb)
    tab[nom] = {"erreurs_pb": np.round(e, 2).tolist(), "mae": round(float(np.abs(e).mean()), 2),
                "max": round(float(np.abs(e).max()), 2), "rmse": round(float(np.sqrt((e**2).mean())), 2),
                "saut_forward_pb": round(float(saut), 2), "rugosite": round(float(rugosite), 4),
                "R_1": round(float(pc(c["R"](1.0))), 3), "R_5": round(float(pc(c["R"](5.0))), 3),
                "R_10": round(float(pc(c["R"](10.0))), 3), "R_20": round(float(pc(c["R"](20.0))), 3),
                "R_30": round(float(pc(c["R"](30.0))), 3)}
res["bam_tableau"] = tab

# ---- figure : méthodes directes (taux et forwards)
ra_obs = bam_taux_actuariels(bam)
fig, axs = plt.subplots(1, 2, figsize=(9.5, 3.7))
for (m, c), col in zip(directes.items(), (BLEU, ORANGE, VERT)):
    axs[0].plot(t, pc(cont_vers_actu(c["R"](t))), color=col, lw=1.8, label=noms_dir[m])
    axs[1].plot(t, pc(forward_instantane(c["R"], t)), color=col, lw=1.4, label=noms_dir[m])
axs[0].scatter(bam.maturite, pc(ra_obs), color="k", zorder=5, s=18, label="Taux BAM observés")
axs[0].set_title("Taux zéro-coupon (actuariel)"); axs[1].set_title("Taux forward instantané")
for a in axs: a.set_xlabel("Maturité (années)"); a.set_ylabel("%")
axs[0].legend(frameon=False, fontsize=8); fig.tight_layout(); fig.savefig(FIG + "bam_directes.png"); plt.close()

# ---- figure : directe (spline) vs indirectes
fig, axs = plt.subplots(1, 2, figsize=(9.5, 3.7))
for nom, col, ls in (("Spline cubique", GRIS, "--"), ("Nelson--Siegel", BLEU, "-"), ("Svensson", ORANGE, "-")):
    c = methodes[nom]; lab = nom.replace("--", "-")
    axs[0].plot(t, pc(cont_vers_actu(c["R"](t))), color=col, lw=1.8, ls=ls, label=lab)
    axs[1].plot(t, pc(forward_instantane(c["R"], t)), color=col, lw=1.6, ls=ls, label=lab)
axs[0].scatter(bam.maturite, pc(ra_obs), color="k", zorder=5, s=18, label="Taux BAM observés")
axs[0].set_title("Taux zéro-coupon (actuariel)"); axs[1].set_title("Taux forward instantané")
for a in axs: a.set_xlabel("Maturité (années)"); a.set_ylabel("%")
axs[0].legend(frameon=False, fontsize=8); fig.tight_layout(); fig.savefig(FIG + "bam_indirectes.png"); plt.close()

# ---- figure : erreurs par instrument
fig, ax = plt.subplots(figsize=(9, 3.4))
noms = list(methodes); w = 0.16; x = np.arange(len(bam))
cols = (BLEU, ORANGE, VERT, ROUGE, GRIS)
for i, (nom, col) in enumerate(zip(noms, cols)):
    ax.bar(x + (i - 2) * w, tab[nom]["erreurs_pb"], w, color=col, label=nom.replace("--", "-"))
ax.set_xticks(x); ax.set_xticklabels([f"{m:.1f} an" if m < 1 else f"{m:.1f} ans" for m in bam.maturite], fontsize=8)
ax.axhline(0, color="k", lw=.6); ax.set_ylabel("Écart de rendement (pb)")
ax.legend(frameon=False, fontsize=8, ncol=5, loc="upper center", bbox_to_anchor=(.5, 1.13))
fig.tight_layout(); fig.savefig(FIG + "bam_erreurs.png"); plt.close()

# =====================================================================
# B. BCE : validation du code et formes de courbe
# =====================================================================
bce = charger_bce("../data/bce_svensson_params.csv")
mats = np.array([0.25, 0.5, 0.75] + list(range(1, 31)), float)
spot = lambda d, tt: svensson_bce(bce.loc[d].values, tt)
s21 = bce.loc["2020-01-01":"2021-12-31"]; R10_21 = np.array([spot(d, 10.0) for d in s21.index])
d_neg = s21.index[np.argmin(R10_21)]
s23 = bce.loc["2023-01-01":"2023-12-31"]; pente = np.array([spot(d, 1.0) - spot(d, 10.0) for d in s23.index])
d_inv = s23.index[np.argmax(pente)]
d_rec = bce.index[-1]
dates = {"Taux négatifs": d_neg, "Courbe inversée": d_inv, "Date récente": d_rec}
res["bce_dates"] = {k: str(v.date()) for k, v in dates.items()}

bce_res = {}
for nom, d in dates.items():
    R_vrai = spot(d, mats)
    # 1) Validation de l'estimation Svensson : on retrouve les paramètres de la BCE ?
    p_sv, R_sv_fit = ajuster_sur_taux(mats, R_vrai, "sv")
    # 2) Nelson-Siegel (4 paramètres) : rigidité
    p_ns, R_ns_fit = ajuster_sur_taux(mats, R_vrai, "ns")
    # 3) Bootstrapping : taux au pair BCE (annuels 1..30) -> on retrouve exactement la courbe ?
    B_ann = np.exp(-spot(d, np.arange(1, 31.0)) * np.arange(1, 31.0))
    pair = pair_depuis_B(B_ann)
    B_boot = bootstrap_pair(pair)
    err_boot = np.max(np.abs(-np.log(B_boot) / np.arange(1, 31) - spot(d, np.arange(1, 31.0)))) * 1e4
    # 4) Directe avec peu de points (maturités standard) : erreur d'interpolation
    std = np.array([1, 2, 3, 5, 7, 10, 15, 20, 30], float)
    pair_interp = np.interp(np.arange(1, 31.0), std, pair[(std - 1).astype(int)])
    B_b2 = bootstrap_pair(pair_interp)
    R_b2 = -np.log(B_b2) / np.arange(1, 31)
    err_interp = (R_b2 - spot(d, np.arange(1, 31.0))) * 1e4
    bce_res[nom] = {"date": str(d.date()), "params_bce": bce.loc[d].round(4).tolist(),
                    "params_sv_estimes": np.round(np.r_[p_sv[:4] * 100, p_sv[4:]], 4).tolist(),
                    "rmse_sv_pb": round(float(np.sqrt(np.mean((R_sv_fit - R_vrai) ** 2)) * 1e4), 3),
                    "params_ns": np.round(np.r_[p_ns[:3] * 100, p_ns[3:]], 4).tolist(),
                    "rmse_ns_pb": round(float(np.sqrt(np.mean((R_ns_fit - R_vrai) ** 2)) * 1e4), 2),
                    "max_ns_pb": round(float(np.max(np.abs(R_ns_fit - R_vrai)) * 1e4), 2),
                    "err_bootstrap_complet_pb": float(f"{err_boot:.2e}"),
                    "err_interp_max_pb": round(float(np.max(np.abs(err_interp))), 2),
                    "err_interp_moy_pb": round(float(np.mean(np.abs(err_interp))), 2),
                    "R1": round(float(pc(spot(d, 1.0))), 3), "R10": round(float(pc(spot(d, 10.0))), 3),
                    "R30": round(float(pc(spot(d, 30.0))), 3), "_err_interp": err_interp, "_Rns": R_ns_fit}
res["bce"] = {k: {kk: vv for kk, vv in v.items() if not kk.startswith("_")} for k, v in bce_res.items()}

# ---- figure : 3 courbes BCE + ajustement Nelson-Siegel
fig, axs = plt.subplots(1, 2, figsize=(9.5, 3.7))
tt = np.linspace(0.25, 30, 300)
for (nom, d), col in zip(dates.items(), (BLEU, ORANGE, VERT)):
    axs[0].plot(tt, pc(spot(d, tt)), color=col, lw=2, label=f"{nom} ({d.date():%d/%m/%Y})")
    axs[0].plot(mats, pc(bce_res[nom]["_Rns"]), color=col, lw=1, ls="--")
    axs[1].plot(np.arange(1, 31), bce_res[nom]["_err_interp"], color=col, lw=1.6, marker="o", ms=3, label=nom)
axs[0].axhline(0, color="k", lw=.6); axs[0].set_title("Courbes BCE (traits pleins) et Nelson-Siegel (tirets)")
axs[0].set_xlabel("Maturité (années)"); axs[0].set_ylabel("Taux zéro-coupon continu (%)"); axs[0].legend(frameon=False, fontsize=8)
axs[1].axhline(0, color="k", lw=.6); axs[1].set_title("Bootstrapping avec 9 maturités seulement")
axs[1].set_xlabel("Maturité (années)"); axs[1].set_ylabel("Écart à la courbe BCE (pb)"); axs[1].legend(frameon=False, fontsize=8)
fig.tight_layout(); fig.savefig(FIG + "bce_courbes.png"); plt.close()

# =====================================================================
# C. Modèles stochastiques
# =====================================================================
sto = {}
# ---- C1. calibration risque-neutre sur des courbes
cibles = {"BAM": (mats, directes["spline"]["R"](mats))}
for nom, d in dates.items():
    cibles["BCE " + nom.lower()] = (mats, spot(d, mats))
fits = {}
for nom, (tt_, R_) in cibles.items():
    fits[nom] = {}
    for mod in ("vasicek", "cir"):
        p, Rm = calibrer_sur_courbe(tt_, R_, mod)
        e = (Rm - R_) * 1e4
        fits[nom][mod] = {"r0": round(100 * p[0], 3), "a": round(p[1], 4), "b": round(100 * p[2], 3),
                          "sigma": round(p[3] if mod == "cir" else 100 * p[3], 4),
                          "rmse_pb": round(float(np.sqrt(np.mean(e**2))), 2), "max_pb": round(float(np.max(np.abs(e))), 2),
                          "feller": bool(2 * p[1] * p[2] >= p[3] ** 2) if mod == "cir" else None,
                          "_p": p, "_R": Rm}
sto["calibration"] = {k: {m: {kk: vv for kk, vv in v.items() if not kk.startswith("_")} for m, v in d.items()}
                      for k, d in fits.items()}

fig, axs = plt.subplots(1, 2, figsize=(9.5, 3.7))
for ax, nom in zip(axs, ("BAM", "BCE taux négatifs")):
    tt_, R_ = cibles[nom]
    ax.scatter(tt_, pc(R_), color="k", s=12, zorder=5, label="Courbe de marché")
    ax.plot(tt_, pc(fits[nom]["vasicek"]["_R"]), color=BLEU, lw=2, label="Vasicek calibré")
    ax.plot(tt_, pc(fits[nom]["cir"]["_R"]), color=ORANGE, lw=2, ls="--", label="CIR calibré")
    ax.axhline(0, color="k", lw=.6); ax.set_xlabel("Maturité (années)"); ax.set_ylabel("Taux zéro-coupon continu (%)")
    ax.set_title("Bank Al-Maghrib, 30/10/2026" if nom == "BAM" else f"BCE, {dates['Taux négatifs'].date():%d/%m/%Y}")
    ax.legend(frameon=False, fontsize=8)
fig.tight_layout(); fig.savefig(FIG + "stoch_calibration.png"); plt.close()

# ---- C2. estimation historique sur le taux court BCE (proxy : taux zéro-coupon 3 mois)
r_hist = np.array([svensson_bce(v, 0.25) for v in bce.values])
idx = bce.index
dt = 1 / 252
va_full = estimer_vasicek_historique(r_hist, dt)
cir_full = estimer_cir_historique(r_hist, dt)
mask = idx >= "2023-01-01"
r_rec = r_hist[mask]
va_rec = estimer_vasicek_historique(r_rec, dt); cir_rec = estimer_cir_historique(r_rec, dt)
sto["historique"] = {
    "periode_complete": f"{idx[0].date()} - {idx[-1].date()}", "n_obs": int(len(r_hist)),
    "part_negatifs": round(float(np.mean(r_hist < 0)) * 100, 1),
    "min_pct": round(float(r_hist.min() * 100), 3), "max_pct": round(float(r_hist.max() * 100), 3),
    "vasicek_complet": {"a": round(va_full[0], 4), "b": round(100 * va_full[1], 3), "sigma": round(100 * va_full[2], 3)},
    "cir_complet": None if cir_full is None else "ok",
    "vasicek_2023": {"a": round(va_rec[0], 4), "b": round(100 * va_rec[1], 3), "sigma": round(100 * va_rec[2], 3)},
    "cir_2023": None if cir_rec is None else {"a": round(cir_rec[0], 4), "b": round(100 * cir_rec[1], 3), "sigma": round(cir_rec[2], 4)},
    "r_dernier": round(float(100 * r_hist[-1]), 3)}
fig, ax = plt.subplots(figsize=(9, 3.2))
ax.plot(idx, pc(r_hist), color=BLEU, lw=1)
ax.axhline(0, color="k", lw=.6); ax.axvline(pd.Timestamp("2023-01-01"), color=ORANGE, ls="--", lw=1)
ax.text(pd.Timestamp("2023-02-01"), pc(r_hist).max() * .9, "sous-période\n2023-2026", color=ORANGE, fontsize=8)
ax.set_ylabel("Taux 3 mois (%)"); fig.tight_layout(); fig.savefig(FIG + "bce_taux_court.png"); plt.close()

# ---- C3. validation Monte-Carlo (paramètres calibrés sur BAM)
mc = {}
for mod in ("vasicek", "cir"):
    r0, a, b, s = fits["BAM"][mod]["_p"]
    for T in (5.0, 10.0):
        A, D = (vasicek_AD if mod == "vasicek" else cir_AD)(T, a, b, s)
        exact = float(np.exp(A - D * r0))
        m, se = zc_monte_carlo(r0, a, b, s, T, int(T * 100), 50000, mod, graine=1)
        mc[f"{mod}_{int(T)}"] = {"exact": round(exact, 5), "mc": round(float(m), 5), "ic95": round(float(1.96 * se), 5)}
sto["monte_carlo"] = mc

# ---- C4. simulation de scénarios : paramètres HISTORIQUES 2023-2026, départ = dernier taux 3 mois BCE
fig, axs = plt.subplots(1, 2, figsize=(9.5, 3.5), sharey=True)
T, n, M = 5.0, 500, 20000; tg = np.linspace(0, T, n + 1)
quant = {}
for ax, mod, col, prm in zip(axs, ("vasicek", "cir"), (BLEU, ORANGE), (va_rec, cir_rec)):
    a, b, s = prm; r0 = r_hist[-1]
    r = simuler(r0, a, b, s, T, n, M, mod, graine=3)
    q = np.percentile(r, [5, 25, 50, 75, 95], axis=0)
    ax.fill_between(tg, pc(q[0]), pc(q[4]), color=col, alpha=.15, label="5 %-95 %")
    ax.fill_between(tg, pc(q[1]), pc(q[3]), color=col, alpha=.3, label="25 %-75 %")
    ax.plot(tg, pc(q[2]), color=col, lw=2, label="Médiane")
    for k in range(3): ax.plot(tg, pc(r[k]), color=col, lw=.6, alpha=.8)
    ax.axhline(0, color="k", lw=.6); ax.set_title("Vasicek" if mod == "vasicek" else "CIR"); ax.set_xlabel("Horizon (années)")
    quant[mod] = {"p5_5ans": round(float(pc(q[0][-1])), 2), "p50_5ans": round(float(pc(q[2][-1])), 2),
                  "p95_5ans": round(float(pc(q[4][-1])), 2), "proba_negatif_5ans": round(float(np.mean(r[:, -1] < 0)) * 100, 2),
                  "p5_1an": round(float(pc(q[0][100])), 2), "p95_1an": round(float(pc(q[4][100])), 2)}
axs[0].set_ylabel("Taux court simulé (%)"); axs[0].legend(frameon=False, fontsize=8)
fig.tight_layout(); fig.savefig(FIG + "stoch_simulation.png"); plt.close()
sto["simulation_bce_historique"] = quant
res["stochastique"] = sto

json.dump(res, open("../resultats.json", "w"), indent=1, ensure_ascii=False, default=float)
print(json.dumps(res, indent=1, ensure_ascii=False, default=float))
