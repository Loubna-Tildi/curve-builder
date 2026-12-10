"""
Moteur de calcul : construction de la courbe des taux zéro-coupon.
Conventions internes : taux en décimal, maturités en années,
taux zéro-coupon en capitalisation CONTINUE sauf mention contraire.

Contenu
  1. Outils (conversions, forwards)
  2. Données (BCE, BAM)
  3. Méthodes directes : bootstrapping + interpolations
  4. Méthodes indirectes : Nelson-Siegel, Svensson (moindres carrés)
  5. Modèles stochastiques : Vasicek, CIR (formules fermées, calibration, simulation)
"""
import numpy as np
import pandas as pd
from datetime import datetime
from scipy.optimize import least_squares, brentq
from scipy.interpolate import CubicSpline

# =====================================================================
# 1. Outils
# =====================================================================
def actu_vers_cont(ra):
    return np.log1p(ra)

def cont_vers_actu(rc):
    return np.expm1(rc)

def forward_instantane(fonction_R, t, h=1e-4):
    """f(0,t) = R + t dR/dt, par différence centrée."""
    t = np.asarray(t, float)
    return fonction_R(t) + t * (fonction_R(t + h) - fonction_R(np.maximum(t - h, 1e-6))) / (t + h - np.maximum(t - h, 1e-6))

# =====================================================================
# 2. Données
# =====================================================================
def charger_bce(chemin):
    """Paramètres Svensson de la BCE (en %), indexés par date."""
    df = pd.read_csv(chemin)
    df = df.rename(columns=lambda c: c.split(" (")[0].replace("AAA yield curve - ", ""))
    df["DATE"] = pd.to_datetime(df["DATE"])
    df = df.set_index("DATE")[["Beta 0", "Beta 1", "Beta 2", "Beta 3", "Tau 1", "Tau 2"]].astype(float)
    df.columns = ["b0", "b1", "b2", "b3", "t1", "t2"]
    return df

def charger_bam(chemin):
    """Courbe des taux de référence BAM : maturité (années), taux (décimal), nb de jours."""
    lignes = open(chemin, encoding="utf-8").read().strip().splitlines()
    out = []
    for l in lignes[3:]:
        p = [x.strip('"') for x in l.split(";")]
        if p[0].startswith("Total") or len(p) < 4 or not p[2]:
            continue
        ech = datetime.strptime(p[0], "%d/%m/%Y")
        val = datetime.strptime(p[3], "%d/%m/%Y")
        taux = float(p[2].replace("%", "").replace(",", ".").strip()) / 100
        jours = (ech - val).days
        out.append({"echeance": ech.date(), "jours": jours, "maturite": jours / 365, "taux": taux})
    return pd.DataFrame(out), val.date()

# =====================================================================
#  Instruments BAM : des titres réels, que l'on peut "repricer"
#  - moins d'un an : taux monétaire simple (base 360), zéro-coupon
#  - plus d'un an  : rendement actuariel (base 365) d'une obligation à
#    coupon annuel ; on suppose coupon = rendement (titre proche du pair)
# =====================================================================
def flux_instrument(jours, taux):
    """Dates (années) et montants des flux pour 100 de nominal."""
    T = jours / 365
    if jours <= 365:
        return np.array([T]), np.array([100 * (1 + taux * jours / 360)])
    dates = np.sort(np.arange(T, 0, -1.0))           # coupons annuels en remontant depuis l'échéance
    flux = np.full(dates.shape, 100 * taux); flux[-1] += 100
    return dates, flux

def prix_au_taux(jours, taux):
    """Prix (pied de coupon + couru = prix plein) au rendement observé."""
    dates, flux = flux_instrument(jours, taux)
    if jours <= 365:
        return 100.0
    return float(np.sum(flux / (1 + taux) ** dates))

def rendement_depuis_prix(jours, coupon, prix):
    """Taux de rendement implicite d'un prix (même convention que l'instrument)."""
    dates, flux = flux_instrument(jours, coupon)
    if jours <= 365:
        return (flux[0] / prix - 1) * 360 / jours
    return brentq(lambda y: np.sum(flux / (1 + y) ** dates) - prix, -0.5, 1.0)

def duration(jours, taux):
    dates, flux = flux_instrument(jours, taux)
    if jours <= 365:
        return dates[0]
    v = flux / (1 + taux) ** dates
    return float(np.sum(dates * v) / np.sum(v))

def erreurs_repricing(df, fonction_B):
    """Écart (points de base) entre rendement recalculé avec la courbe et rendement observé."""
    err = []
    for _, r in df.iterrows():
        dates, flux = flux_instrument(r.jours, r.taux)
        prix_modele = float(np.sum(flux * fonction_B(dates)))
        y = rendement_depuis_prix(r.jours, r.taux, prix_modele)
        err.append((y - r.taux) * 1e4)
    return np.array(err)

# =====================================================================
# 3. Méthodes directes
# =====================================================================
def bootstrap_pair(c):
    """Taux au pair annuels c[0..n-1] (maturités 1..n) -> facteurs d'actualisation B(0,1..n)."""
    B = np.zeros(len(c))
    for k, ck in enumerate(c):
        B[k] = (1 - ck * B[:k].sum()) / (1 + ck)
    return B

def bam_taux_actuariels(df):
    """Rend tous les taux comparables : taux monétaires (<1 an) convertis en actuariel."""
    ra = np.array(df.taux.values, dtype=float)
    court = df.jours.values <= 365
    j = df.jours.values[court]
    ra[court] = (1 + df.taux.values[court] * j / 360) ** (365 / j) - 1
    return ra

def courbe_directe(df, n_max=30, interpolation="lineaire"):
    """
    Méthode directe (pratique de place) :
      1. taux actuariels interpolés linéairement -> grille annuelle de taux au pair 1..n_max
      2. bootstrapping -> B(0,1..n_max)
      3. interpolation entre les nœuds (0 et maturités du marché monétaire inclus)
    Renvoie une fonction B(t) et les nœuds.
    """
    ra = bam_taux_actuariels(df)
    T = df.maturite.values
    grille = np.arange(1, n_max + 1, dtype=float)
    pair = np.interp(grille, T, ra)                     # extrapolation plate aux extrémités
    B_ann = bootstrap_pair(pair)
    # nœuds : instruments monétaires (zéro-coupons exacts) + grille annuelle
    court = df.jours.values <= 365
    t_c = T[court]; B_c = 1 / (1 + df.taux.values[court] * df.jours.values[court] / 360)
    t_n = np.concatenate([[0.0], t_c, grille]); B_n = np.concatenate([[1.0], B_c, B_ann])
    ordre = np.argsort(t_n); t_n, B_n = t_n[ordre], B_n[ordre]
    t_n, idx = np.unique(t_n, return_index=True); B_n = B_n[idx]
    R_n = np.where(t_n > 0, -np.log(B_n) / np.maximum(t_n, 1e-12), 0)
    R_n[0] = R_n[1]                                     # taux en 0 : prolongement plat

    if interpolation == "lineaire":                     # linéaire sur les taux
        R = lambda t: np.interp(t, t_n, R_n)
        B = lambda t: np.exp(-R(np.asarray(t, float)) * np.asarray(t, float))
    elif interpolation == "logB":                       # linéaire sur ln B  <=> forward constant
        lnB = np.log(B_n)
        f_der = (lnB[-2] - lnB[-1]) / (t_n[-1] - t_n[-2])   # dernier forward, prolongé au-delà
        def B(t):
            t = np.asarray(t, float)
            return np.exp(np.where(t <= t_n[-1], np.interp(t, t_n, lnB), lnB[-1] - f_der * (t - t_n[-1])))
        R = lambda t: -np.log(B(t)) / np.maximum(np.asarray(t, float), 1e-12)
    elif interpolation == "spline":                     # spline cubique naturelle sur les taux
        cs = CubicSpline(t_n, R_n, bc_type="natural")
        R = lambda t: cs(np.clip(t, 0, t_n[-1]))
        B = lambda t: np.exp(-R(np.asarray(t, float)) * np.asarray(t, float))
    else:
        raise ValueError(interpolation)
    return {"B": B, "R": R, "noeuds_t": t_n, "noeuds_B": B_n, "pair": pair, "grille": grille}

# =====================================================================
# 4. Méthodes indirectes : Nelson-Siegel et Svensson (taux continus)
# =====================================================================
def _f1(t, lam):
    x = np.maximum(np.asarray(t, float), 1e-8) / lam
    return (1 - np.exp(-x)) / x

def R_ns(t, b0, b1, b2, lam):
    f1 = _f1(t, lam); x = np.maximum(np.asarray(t, float), 1e-8) / lam
    return b0 + b1 * f1 + b2 * (f1 - np.exp(-x))

def R_sv(t, b0, b1, b2, b3, l1, l2):
    x2 = np.maximum(np.asarray(t, float), 1e-8) / l2
    return R_ns(t, b0, b1, b2, l1) + b3 * (_f1(t, l2) - np.exp(-x2))

def ajuster_sur_prix(df, modele="ns", departs=None):
    """
    Moindres carrés pondérés sur les PRIX des instruments (poids 1/duration),
    ce qui revient à peu près à minimiser les écarts de rendement.
    """
    instr = []
    for _, r in df.iterrows():
        d, f = flux_instrument(r.jours, r.taux)
        instr.append((d, f, prix_au_taux(r.jours, r.taux), duration(r.jours, r.taux)))
    Rf = R_ns if modele == "ns" else R_sv
    def residus(p):
        return np.array([(np.sum(f * np.exp(-Rf(d, *p) * d)) - P) / D for d, f, P, D in instr])
    if modele == "ns":
        lb, ub = [-0.2, -0.3, -0.5, 0.05], [0.3, 0.3, 0.5, 30]
        departs = departs or [[b0, b1, b2, l] for b0 in (0.03, 0.05) for b1 in (-0.02, 0.0)
                              for b2 in (-0.02, 0.02) for l in (0.5, 2, 5)]
    else:
        lb, ub = [-0.2, -0.3, -0.5, -0.5, 0.05, 0.05], [0.3, 0.3, 0.5, 0.5, 30, 30]
        departs = departs or [[b0, b1, b2, b3, l1, l2] for b0 in (0.03, 0.05) for b1 in (-0.02, 0.0)
                              for b2 in (-0.02, 0.02) for b3 in (-0.02, 0.02) for l1, l2 in ((1, 5), (2, 10), (0.5, 8))]
    best = None
    for x0 in departs:
        try:
            res = least_squares(residus, x0, bounds=(lb, ub), x_scale="jac", max_nfev=4000)
        except ValueError:
            continue
        if best is None or res.cost < best.cost:
            best = res
    p = best.x
    B = lambda t, p=p: np.exp(-Rf(t, *p) * np.asarray(t, float))
    return {"params": p, "R": lambda t, p=p: Rf(t, *p), "B": B, "cout": best.cost}

def ajuster_sur_taux(t, R_obs, modele="ns"):
    """Ajustement direct sur des taux zéro-coupon (continus). Sert à valider le code sur la BCE."""
    Rf = R_ns if modele == "ns" else R_sv
    if modele == "ns":
        lb, ub = [-0.2, -0.3, -0.5, 0.05], [0.3, 0.3, 0.5, 30]
        departs = [[b0, b1, b2, l] for b0 in (0.0, 0.03) for b1 in (-0.02, 0.02)
                   for b2 in (-0.03, 0.03) for l in (0.5, 2, 5)]
    else:
        lb, ub = [-0.2, -0.3, -0.5, -0.5, 0.05, 0.05], [0.3, 0.3, 0.5, 0.5, 30, 30]
        departs = [[b0, b1, b2, b3, l1, l2] for b0 in (0.0, 0.03) for b1 in (-0.02, 0.02)
                   for b2 in (-0.03, 0.03) for b3 in (-0.05, 0.05) for l1, l2 in ((1, 10), (2, 12), (0.5, 5))]
    best = None
    for x0 in departs:
        res = least_squares(lambda p: Rf(t, *p) - R_obs, x0, bounds=(lb, ub), x_scale="jac", max_nfev=5000)
        if best is None or res.cost < best.cost:
            best = res
    return best.x, Rf(t, *best.x)

def svensson_bce(params_pct, t):
    """Taux zéro-coupon continu de la BCE à partir de ses paramètres publiés (en %)."""
    b0, b1, b2, b3, t1, t2 = params_pct
    return R_sv(t, b0 / 100, b1 / 100, b2 / 100, b3 / 100, t1, t2)

def pair_depuis_B(B_annuels):
    """Taux au pair (coupon annuel) pour les maturités 1..n."""
    return (1 - B_annuels) / np.cumsum(B_annuels)

# =====================================================================
# 5. Modèles stochastiques de taux court
# =====================================================================
def vasicek_AD(tau, a, b, s):
    tau = np.asarray(tau, float)
    D = (1 - np.exp(-a * tau)) / a
    A = (b - s**2 / (2 * a**2)) * (D - tau) - s**2 * D**2 / (4 * a)
    return A, D

def cir_AD(tau, a, b, s):
    tau = np.asarray(tau, float)
    g = np.sqrt(a**2 + 2 * s**2); e = np.expm1(g * tau); den = (g + a) * e + 2 * g
    D = 2 * e / den
    A = (2 * a * b / s**2) * np.log(2 * g * np.exp((a + g) * tau / 2) / den)
    return A, D

def R_affine(tau, r0, a, b, s, modele="vasicek"):
    A, D = (vasicek_AD if modele == "vasicek" else cir_AD)(tau, a, b, s)
    tau = np.maximum(np.asarray(tau, float), 1e-8)
    return (D * r0 - A) / tau

def calibrer_sur_courbe(t, R_obs, modele="vasicek"):
    """Paramètres risque-neutres (r0, a, b, sigma) qui reproduisent au mieux une courbe."""
    if modele == "vasicek":
        lb, ub = [-0.05, 0.01, -0.05, 1e-4], [0.2, 5, 0.15, 0.05]     # bornes réalistes : b <= 15 %, sigma <= 5 %
    else:
        lb, ub = [1e-6, 0.01, 1e-6, 1e-4], [0.2, 5, 0.15, 0.5]       # b <= 15 %, sigma <= 0,5
    departs = [[r, a, b, s] for r in (max(R_obs[0], 1e-3), 0.02) for a in (0.1, 0.5, 1.5)
               for b in (max(R_obs[-1], 1e-3), 0.04) for s in ((0.01, 0.05) if modele == "vasicek" else (0.05, 0.15))]
    best = None
    for x0 in departs:
        x0 = np.clip(x0, lb, ub)
        res = least_squares(lambda p: R_affine(t, *p, modele=modele) - R_obs, x0, bounds=(lb, ub),
                            x_scale="jac", max_nfev=5000)
        if best is None or res.cost < best.cost:
            best = res
    return best.x, R_affine(t, *best.x, modele=modele)

def estimer_vasicek_historique(r, dt):
    """Régression AR(1) : r_{t+dt} = alpha + beta r_t + eps."""
    x, y = r[:-1], r[1:]
    beta, alpha = np.polyfit(x, y, 1)
    eps = y - (alpha + beta * x)
    a = -np.log(beta) / dt; b = alpha / (1 - beta)
    s = np.sqrt(eps.var(ddof=2) * 2 * a / (1 - np.exp(-2 * a * dt)))
    return a, b, s

def estimer_cir_historique(r, dt):
    """
    Discrétisation d'Euler divisée par sqrt(r) :
      (r_{t+1}-r_t)/sqrt(r_t) = a b dt/sqrt(r_t) - a dt sqrt(r_t) + sigma sqrt(dt) eps
    Régression sans constante ; n'a de sens que si tous les taux sont > 0.
    """
    x, y = r[:-1], r[1:]
    if np.any(x <= 0):
        return None
    sq = np.sqrt(x)
    Y = (y - x) / sq
    X = np.column_stack([dt / sq, -dt * sq])
    coef, *_ = np.linalg.lstsq(X, Y, rcond=None)
    a = coef[1]; b = coef[0] / a
    s = np.std(Y - X @ coef, ddof=2) / np.sqrt(dt)
    return a, b, s

def simuler(r0, a, b, s, T, n, M, modele="vasicek", graine=0):
    """Trajectoires du taux court. Vasicek : schéma exact ; CIR : Euler avec troncature."""
    rng = np.random.default_rng(graine)
    dt = T / n
    r = np.empty((M, n + 1)); r[:, 0] = r0
    if modele == "vasicek":
        ea = np.exp(-a * dt); sd = s * np.sqrt((1 - ea**2) / (2 * a))
        for k in range(n):
            r[:, k + 1] = r[:, k] * ea + b * (1 - ea) + sd * rng.standard_normal(M)
    else:
        for k in range(n):
            rp = np.maximum(r[:, k], 0)
            r[:, k + 1] = r[:, k] + a * (b - rp) * dt + s * np.sqrt(rp * dt) * rng.standard_normal(M)
    return r

def zc_monte_carlo(r0, a, b, s, T, n, M, modele="vasicek", graine=0):
    r = simuler(r0, a, b, s, T, n, M, modele, graine)
    integ = (r[:, :-1] if modele == "vasicek" else np.maximum(r[:, :-1], 0)).sum(axis=1) * (T / n)
    v = np.exp(-integ)
    return v.mean(), v.std(ddof=1) / np.sqrt(M)
