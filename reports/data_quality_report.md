# Rapport de qualité des données — CFG-42

- Observations (grille 1 min) : **525,600**
- Période : 2022-09-05 01:00:00 → 2023-09-05 00:59:00
- Doublons de date : 0 | lignes dupliquées : 0
- Valeurs infinies : {'Torque': 0, 'Vibration': 0, 'Temp_Solid': 0, 'Temp_Liquid': 0}
- Manquants bruts : {'Torque': 43094, 'Vibration': 43094, 'Temp_Solid': 43094, 'Temp_Liquid': 58704} ({'Torque': 8.199, 'Vibration': 8.199, 'Temp_Solid': 8.199, 'Temp_Liquid': 11.169} %)

## Blocs manquants (3 capteurs)
- 2023-06-02 20:00:00 → 2023-06-29 15:07:00 (38588 min)
- 2023-05-06 08:32:00 → 2023-05-09 11:05:00 (4474 min)
- 2022-10-05 10:07:00 → 2022-10-05 10:35:00 (29 min)
- 2022-10-11 08:30:00 → 2022-10-11 08:30:00 (1 min)
- 2023-08-03 15:06:00 → 2023-08-03 15:06:00 (1 min)
- 2023-09-04 23:28:00 → 2023-09-04 23:28:00 (1 min)

## Zéros suspects Temp_Liquid
- 60393 valeurs à 0 en 34 blocs (plus long : 39460 min depuis 2022-11-03 04:50:00). Traitées comme invalides (NaN + indicateur).

## Rupture de régime de la vibration
- Saut de la vibration (médiane ≈0,3 → >2 mm/s) détecté le 2022-11-08

## Dépassements des seuils d'alarme DCS
- Torque ≥ 85.0 : 79243 (16.423 % des valeurs valides)
- Vibration ≥ 12.0 : 394 (0.082 % des valeurs valides)
- Temp_Solid ≥ 85.0 : 0 (0.0 % des valeurs valides)
- Temp_Liquid ≥ 85.0 : 7 (0.002 % des valeurs valides)

## Traitement
- Imputations (lacunes ≤ 10 min) : {'Torque': 3, 'Vibration': 3, 'Temp_Solid': 3, 'Temp_Liquid': 69}
- Manquants après nettoyage : {'Torque': 43091, 'Vibration': 43091, 'Temp_Solid': 43091, 'Temp_Liquid': 119028}
- Part en marche (torque ≥ 10 %) : 86.16 %
- Lignes modélisables : 327,851

Les valeurs extrêmes n'ont **pas** été supprimées (anomalies industrielles potentielles).