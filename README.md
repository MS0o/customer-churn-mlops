# Customer Churn Prediction - MLOps (GitHub, Optuna & MLflow)

Projet collaboratif de prédiction du désabonnement client (Telco Customer Churn) avec suivi des expériences sous MLflow et optimisation d'hyperparamètres sous Optuna.

## 1. Installation et lancement du serveur MLflow

    conda create -n mlflow-env python=3.12 -y
    conda activate mlflow-env
    pip install -r requirements.txt
    mlflow ui

L'interface MLflow est accessible à l'adresse : [http://127.0.0.1:5000](http://127.0.0.1:5000)

## 2. Structure du projet

- data/WA_Fn-UseC_-Telco-Customer-Churn.csv : dataset Kaggle Telco Customer Churn.
- src/preprocessing.py : nettoyage (TotalCharges), encodage One-Hot, découpage stratifié Train (60 %) / Validation (20 %) / Test (20 %) et normalisation StandardScaler.
- src/train_rf.py : optimisation Optuna (30 trials, maximisation du F1-score) du modèle Random Forest avec suivi MLflow imbriqué (study_RandomForest et trial_0..29).
- src/evaluate_rf.py : réentraînement du meilleur Random Forest sur Train + Validation, évaluation finale sur Test et enregistrement dans le MLflow Model Registry (TelcoChurnRandomForest).

## 3. Reproduction de la partie Random Forest

1. Placer WA_Fn-UseC_-Telco-Customer-Churn.csv dans le dossier data/.
2. Lancer l'optimisation Optuna (avec mlflow ui actif en arrière-plan) : python src/train_rf.py
3. Évaluer le meilleur modèle sur Test et l'enregistrer dans le Model Registry : python src/evaluate_rf.py

## 4. Résultats obtenus (Random Forest - Test)

- Meilleurs hyperparamètres (Trial 27) : n_estimators=83, max_depth=12, min_samples_split=9, min_samples_leaf=5, max_features='sqrt', class_weight='balanced'
- F1-score (Validation) : 0.6361
- Accuracy (Test) : 0.7544
- Precision (Test) : 0.5253
- Recall (Test) : 0.7781
- F1-score (Test) : 0.6272
- ROC-AUC (Test) : 0.8428
