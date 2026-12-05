# CENTRIFUGE AI — maintenance prédictive de la centrifugeuse Sulzer CFG-42

Dataset : CFG_42_EDS_Data (Arab Potash Company, Sci. Data 2026, DOI 10.1038/s41597-026-07665-7), 4 capteurs au pas d'1 min.

## Installation et exécution
```bash
pip install -r requirements.txt
cp .env.example .env            # optionnel : clés LLM (variables d'environnement)
# placer CFG_42_EDS_Data_.xlsx dans data/raw/ (nom configurable dans utils/config.py)
python run_stage1.py            # nettoyage, qualité, EDA            (~30 s)
python run_pipeline.py          # IF, PCA/HI, prévision, événements  (~2 min) ; ajouter --lstm pour le LSTM AE
python run_explain.py           # explicabilité de l'Isolation Forest
streamlit run app.py
python -m unittest discover -s tests
```
Les artefacts précalculés sont fournis (`data/processed`, `reports/metrics`, `saved_models`).

## Ce qui a été exécuté et vérifié (environnement sans TensorFlow/LightGBM/Optuna/SHAP/Streamlit/Plotly)
- **Exécuté** : nettoyage + qualité + EDA ; features causales ; Isolation Forest (recherche aléatoire) ; PCA/HI ; prévision du HI
  (sklearn HistGradientBoosting en repli de LightGBM) ; explicabilité par occlusion (repli de SHAP) ; rapports PDF/Word ; 8 tests unitaires.
- **Écrit mais NON exécuté ici** : LSTM Autoencoder + Optuna (`models/lstm_autoencoder.py`), SHAP réel, application Streamlit (10 pages,
  seulement compilée), viewer Three.js. **Aucune métrique de ces éléments n'est annoncée.** Premier lancement : corriger d'éventuelles erreurs.
- Jumeau 3D : géométrie **procédurale** Three.js ; pas de modèle Blender/GLB (pas de Blender disponible). Pour un GLB, charger `assets/centrifuge.glb`
  avec GLTFLoader dans `digital_twin/viewer.py` et nommer les meshes comme les composants de `INFO`.

## Points de rigueur à connaître
1. Fichier réel ≠ article : 8,2 % de manquants (l'article annonce 100 %) ; 60 393 zéros suspects sur Temp_Liquid (invalidés) ; rupture de la vibration au 2022-11-08
   (≈0,3 → ≈7,8 mm/s) : la référence saine du HI et l'entraînement sont limités au régime « marche » postérieur à cette date.
2. Aucun label de panne : les métriques F1/ROC/PR de l'Isolation Forest sont calculées contre des **pseudo-labels de seuil** (seuils de surveillance indicatifs en
   val/test, seuils DCS en test_alarme_DCS) fonctions des capteurs : elles mesurent l'accord avec les seuils, pas la détection de défaillances. Torque exclu des pseudo-labels (16 % au-dessus de 85 %).
3. Le HI dérive à la baisse sur l'été (régime de charge/vibration différent de l'entraînement) : écart statistique, pas dégradation prouvée.
4. Prévision du HI : le ML ne bat pas la persistance sur le test pour 12 h et 24 h (sur-apprentissage/dérive) ; la persistance est retenue à 1 h et 6 h sur la validation. Pas de RUL.
5. Prognosabilité non calculable (une seule unité, aucune défaillance confirmée).

## Structure
Voir l'arborescence : `preprocessing/`, `models/`, `explainability/`, `digital_twin/`, `llm/`, `pages/`, `utils/`, `tests/`, `saved_models/`, `reports/`.
