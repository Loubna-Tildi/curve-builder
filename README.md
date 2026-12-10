# Curve Builder

Construction de la courbe des taux zéro-coupon par les trois grandes familles de méthodes, sur des données réelles :

- **Méthodes directes** : bootstrapping, interpolation linéaire sur les taux, linéaire sur ln B, spline cubique
- **Méthodes indirectes** : Nelson-Siegel et Svensson, estimés par moindres carrés sur les prix
- **Modèles stochastiques** : Vasicek et CIR (formules fermées, calibration, simulation Monte-Carlo)

Données : taux de référence des bons du Trésor de **Bank Al-Maghrib** (30/10/2026) et paramètres Svensson de la courbe AAA de la **BCE** (2004-2026).

**Application :** https://loubna-tildi.github.io/curve-builder/
**Rapport :** [docs/rapport_courbe_taux.pdf](docs/rapport_courbe_taux.pdf)

## Contenu
- `index.html` : application web autonome (aucun serveur, données intégrées)
- `moteur/courbes.py` : moteur de calcul Python ; `moteur/analyse.py` : résultats et figures du rapport
- `data/` : données sources

Réalisé par Tildi Loubna.
