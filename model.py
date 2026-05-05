# =============================================================================
# MODÈLE XGBoost - PRÉDICTION DE LA DOSE D'AL2SO4
# Station de Traitement des Eaux - Sidi Khelifa (2018-2019)
# Entrées : TUR_filtre, TE_filtre, pH_filtre, SC_filtre, DO_filtre
# Sortie  : AL2SO4 (Dose de Sulfate d'Aluminium en mg/L)
# =============================================================================

import pandas as pd
import numpy as np
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
import warnings
warnings.filterwarnings('ignore')
import os

from sklearn.model_selection import train_test_split, KFold, cross_val_score
from sklearn.metrics import r2_score, mean_squared_error, mean_absolute_error
import xgboost as xgb

# ==============================================================
# CONFIGURATION
# ==============================================================
FICHIER_FILTRE    = "SIDI KHELIFA DATA_FILTREE.xlsx"
DOSSIER_RESULTATS = "resultats_modele"
VARIABLES_ENTREE  = ['TUR_filtre', 'TE_filtre', 'pH_filtre', 'SC_filtre', 'DO_filtre']
VARIABLE_CIBLE    = 'AL2SO4'
GRAINE            = 42
SAISONS_ORDRE     = ['Hiver', 'Printemps', 'Ete', 'Automne']
COULEURS_SAISONS  = {
    'Hiver':     '#3498DB',
    'Printemps': '#2ECC71',
    'Ete':       '#E74C3C',
    'Automne':   '#E67E22',
}

os.makedirs(DOSSIER_RESULTATS, exist_ok=True)

print("=" * 65)
print("  MODELE XGBOOST --- STATION DE SIDI KHELIFA")
print("=" * 65)

# ==============================================================
# ETAPE 1 : CHARGEMENT DE LA BASE FILTREE
# ==============================================================
print(f"\n[->] Chargement de la base filtree : {FICHIER_FILTRE}")
df = pd.read_excel(FICHIER_FILTRE, engine='openpyxl')
print(f"[OK] {df.shape[0]} lignes x {df.shape[1]} colonnes chargees.")
print(f"     Colonnes disponibles : {list(df.columns)}")

# ==============================================================
# ETAPE 2 : DETECTION DE LA COLONNE DATE
# ==============================================================
col_date = None

# Cas 1 : colonne datetime unique
for col in df.columns:
    serie = df[col]
    if serie.dtype == 'datetime64[ns]':
        col_date = col
        break
    if serie.dtype == object:
        parsed = pd.to_datetime(serie, errors='coerce')
        if parsed.notna().mean() > 0.9:
            df[col] = parsed
            col_date = col
            break

# Cas 2 : date separee en colonnes DD / MM / YY (ou similaires)
if col_date is None:
    cols_lower = {c.lower(): c for c in df.columns}
    candidates = {
        'day':   cols_lower.get('dd') or cols_lower.get('day'),
        'month': cols_lower.get('mm') or cols_lower.get('month'),
        'year':  cols_lower.get('yy') or cols_lower.get('yyyy') or cols_lower.get('year'),
    }
    if all(candidates.values()):
        df['Date'] = pd.to_datetime({
            'day':   df[candidates['day']],
            'month': df[candidates['month']],
            'year':  df[candidates['year']],
        }, errors='coerce')
        # Corriger les annees sur 2 chiffres (18 -> 2018)
        if df['Date'].dt.year.dropna().max() < 100:
            df['Date'] = df['Date'] + pd.offsets.DateOffset(years=2000)
        col_date = 'Date'
        print(f"\n[OK] Date reconstruite depuis colonnes "
              f"{candidates['day']}/{candidates['month']}/{candidates['year']}.")

if col_date is None:
    print("\n[!] Aucune date detectee -- index synthetique Jan 2018 cree.")
    df['Date'] = pd.date_range(start='2018-01-01', periods=len(df), freq='D')
    col_date = 'Date'
else:
    if col_date != 'Date':
        print(f"\n[OK] Colonne date detectee : '{col_date}'")

# ==============================================================
# ETAPE 3 : FEATURE ENGINEERING -- SAISONNALITE
# ==============================================================
print("\n[->] Feature engineering : saisonnalite et variables temporelles...")

df['mois']       = df[col_date].dt.month
df['jour_annee'] = df[col_date].dt.dayofyear


def get_saison(mois):
    if mois in [12, 1, 2]:   return 'Hiver'
    elif mois in [3, 4, 5]:  return 'Printemps'
    elif mois in [6, 7, 8]:  return 'Ete'
    else:                    return 'Automne'


df['saison']     = df['mois'].apply(get_saison)
df['saison_num'] = df['saison'].map({'Hiver': 0, 'Printemps': 1, 'Ete': 2, 'Automne': 3})

# Encodage cyclique du mois (preserve la continuite decembre->janvier)
df['mois_sin'] = np.sin(2 * np.pi * df['mois'] / 12)
df['mois_cos'] = np.cos(2 * np.pi * df['mois'] / 12)

print("\n  Distribution par saison :")
for s in SAISONS_ORDRE:
    n   = (df['saison'] == s).sum()
    pct = n / len(df) * 100
    print(f"    {s:<12} : {n:3d} echantillons ({pct:.1f}%)")

# ==============================================================
# ETAPE 4 : FEATURES RETARDEES (LAG) -- Dynamique temporelle
# ==============================================================
print("\n[->] Ajout des features lag (j-1, j-2, j-3)...")

for var in VARIABLES_ENTREE:
    df[f'{var}_lag1'] = df[var].shift(1)
    df[f'{var}_lag2'] = df[var].shift(2)
    df[f'{var}_lag3'] = df[var].shift(3)

# Supprimer uniquement sur les colonnes utiles (evite les colonnes Unnamed vides)
cols_utiles = VARIABLES_ENTREE + [VARIABLE_CIBLE] + \
    [f'{v}_lag1' for v in VARIABLES_ENTREE] + \
    [f'{v}_lag2' for v in VARIABLES_ENTREE] + \
    [f'{v}_lag3' for v in VARIABLES_ENTREE] + \
    ['mois', 'jour_annee', 'saison', 'saison_num', 'mois_sin', 'mois_cos']
df.dropna(subset=cols_utiles, inplace=True)
df.reset_index(drop=True, inplace=True)
print(f"[OK] Apres suppression des NaN (lags) : {len(df)} echantillons.")

# ==============================================================
# ETAPE 5 : DEFINITION DE LA MATRICE X ET DU VECTEUR y
# ==============================================================
FEATURES_DIRECT = VARIABLES_ENTREE
FEATURES_LAG1   = [f'{v}_lag1' for v in VARIABLES_ENTREE]
FEATURES_LAG2   = [f'{v}_lag2' for v in VARIABLES_ENTREE]
FEATURES_LAG3   = [f'{v}_lag3' for v in VARIABLES_ENTREE]
FEATURES_TEMPS  = ['mois_sin', 'mois_cos', 'jour_annee']

FEATURES = FEATURES_DIRECT + FEATURES_LAG1 + FEATURES_LAG2 + FEATURES_LAG3 + FEATURES_TEMPS

X       = df[FEATURES].values
y       = df[VARIABLE_CIBLE].values
saisons = df['saison'].values

print(f"\n[OK] Matrice X : {X.shape}  |  Vecteur y : {y.shape}")
print(f"     Features   : {len(FEATURES)} "
      f"({len(FEATURES_DIRECT)} direct + "
      f"{len(FEATURES_LAG1)+len(FEATURES_LAG2)+len(FEATURES_LAG3)} lags + "
      f"{len(FEATURES_TEMPS)} temporel)")
print(f"\n  Statistiques de la cible ({VARIABLE_CIBLE}) :")
print(f"    Min={y.min():.2f}  Max={y.max():.2f}  "
      f"Moy={y.mean():.2f}  Ec-type={y.std():.2f}")

# ==============================================================
# ETAPE 6 : SEPARATION TRAIN/TEST (70/30) STRATIFIEE PAR SAISON
# ==============================================================
print("\n" + "=" * 65)
print("  SEPARATION TRAIN / TEST")
print("=" * 65)

X_train, X_test, y_train, y_test, sai_train, sai_test = train_test_split(
    X, y, saisons,
    test_size=0.30,
    random_state=GRAINE,
    stratify=saisons,
)

print(f"\n[OK] Train : {len(X_train)} echantillons ({len(X_train)/len(X)*100:.1f}%)")
print(f"[OK] Test  : {len(X_test)} echantillons ({len(X_test)/len(X)*100:.1f}%)")
print(f"\n  Repartition par saison :")
print(f"    {'Saison':<12} {'Train':>6} {'Test':>6} {'%Train':>8} {'%Test':>8}")
print(f"    {'-'*44}")
for s in SAISONS_ORDRE:
    n_tr = int(np.sum(sai_train == s))
    n_te = int(np.sum(sai_test  == s))
    p_tr = n_tr / len(sai_train) * 100
    p_te = n_te / len(sai_test)  * 100
    print(f"    {s:<12} {n_tr:>6} {n_te:>6} {p_tr:>7.1f}% {p_te:>7.1f}%")

# ==============================================================
# ETAPE 7 : ENTRAINEMENT XGBOOST AVEC EARLY STOPPING
# ==============================================================
print("\n" + "=" * 65)
print("  ENTRAINEMENT DU MODELE XGBOOST")
print("=" * 65)

PARAMS_XGBOOST = {
    'n_estimators'     : 1000,
    'max_depth'        : 5,
    'learning_rate'    : 0.05,
    'subsample'        : 0.80,
    'colsample_bytree' : 0.80,
    'reg_alpha'        : 0.10,
    'reg_lambda'       : 1.00,
    'min_child_weight' : 3,
    'gamma'            : 0.10,
    'random_state'     : GRAINE,
    'n_jobs'           : -1,
}

print("\n  Hyperparametres XGBoost :")
for k, v in PARAMS_XGBOOST.items():
    print(f"    {k:<22} : {v}")

# Sous-ensemble de validation interne (15% du train) pour early stopping
X_tr, X_val, y_tr, y_val = train_test_split(
    X_train, y_train, test_size=0.15, random_state=GRAINE
)

modele = xgb.XGBRegressor(**PARAMS_XGBOOST, early_stopping_rounds=50)
modele.fit(
    X_tr, y_tr,
    eval_set=[(X_tr, y_tr), (X_val, y_val)],
    verbose=100,
)

best_iter = modele.best_iteration
print(f"\n[OK] Entrainement termine. Meilleure iteration : {best_iter + 1}")

# Courbes d'apprentissage depuis les resultats d'evaluation
evals          = modele.evals_result()
rmse_tr_curve  = evals['validation_0']['rmse']
rmse_val_curve = evals['validation_1']['rmse']

# ==============================================================
# ETAPE 8 : PREDICTIONS ET METRIQUES GLOBALES
# ==============================================================
print("\n" + "=" * 65)
print("  METRIQUES DE PERFORMANCE")
print("=" * 65)

y_pred_train = modele.predict(X_train)
y_pred_test  = modele.predict(X_test)


def calculer_metriques(y_true, y_pred):
    r2   = r2_score(y_true, y_pred)
    rmse = float(np.sqrt(mean_squared_error(y_true, y_pred)))
    mae  = float(mean_absolute_error(y_true, y_pred))
    return r2, rmse, mae


r2_tr,  rmse_tr,  mae_tr  = calculer_metriques(y_train, y_pred_train)
r2_te,  rmse_te,  mae_te  = calculer_metriques(y_test,  y_pred_test)

print(f"\n  {'Metrique':<10} {'Train':>12} {'Test':>12}")
print(f"  {'-'*36}")
print(f"  {'R2':<10} {r2_tr:>12.4f} {r2_te:>12.4f}")
print(f"  {'RMSE':<10} {rmse_tr:>12.4f} {rmse_te:>12.4f}")
print(f"  {'MAE':<10} {mae_tr:>12.4f} {mae_te:>12.4f}")

# ==============================================================
# ETAPE 9 : DIAGNOSTIC -- SURAPPRENTISSAGE / SOUS-APPRENTISSAGE
# ==============================================================
print("\n" + "-" * 65)
print("  DIAGNOSTIC DU MODELE")
print("-" * 65)

gap_r2   = r2_tr  - r2_te
gap_rmse = rmse_te - rmse_tr

print(f"\n  Ecart R2   (Train - Test) : {gap_r2:+.4f}")
print(f"  Ecart RMSE (Test - Train) : {gap_rmse:+.4f}")

if gap_r2 > 0.15:
    diagnostic = "SURAPPRENTISSAGE MARQUE"
    conseils = [
        "-> Reduire max_depth (essayer 3-4)",
        "-> Augmenter reg_alpha / reg_lambda",
        "-> Augmenter min_child_weight",
        "-> Reduire n_estimators (early stopping plus agressif)",
        "-> Augmenter subsample / colsample_bytree",
    ]
elif 0.05 < gap_r2 <= 0.15:
    diagnostic = "LEGERE TENDANCE AU SURAPPRENTISSAGE"
    conseils = [
        "-> Augmenter legerement la regularisation (reg_alpha, reg_lambda)",
        "-> Utiliser la validation croisee pour selectionner les hyperparametres",
        "-> Verifier si les features lag n'introduisent pas de fuite de donnees",
    ]
elif r2_te < 0.70:
    diagnostic = "SOUS-APPRENTISSAGE"
    conseils = [
        "-> Augmenter n_estimators",
        "-> Augmenter max_depth (essayer 6-8)",
        "-> Reduire learning_rate avec plus d'iterations",
        "-> Ajouter des features plus discriminantes (interactions, polynomes)",
        "-> Verifier la qualite des donnees (outliers, valeurs aberrantes)",
    ]
else:
    diagnostic = "BONNE GENERALISATION"
    conseils = [
        "-> Tester un tuning fin avec Optuna ou GridSearchCV",
        "-> Ajouter des features d'interaction entre variables physico-chimiques",
        "-> Explorer l'ajout de moyennes mobiles (rolling mean 7j, 14j)",
    ]

print(f"\n  Diagnostic : {diagnostic}")
for c in conseils:
    print(f"    {c}")

# ==============================================================
# ETAPE 10 : ANALYSE PAR SAISON (TEST)
# ==============================================================
print("\n" + "-" * 65)
print("  PERFORMANCES PAR SAISON (ensemble de TEST)")
print("-" * 65)

print(f"\n  {'Saison':<12} {'R2':>8} {'RMSE':>10} {'MAE':>10} {'N':>5}")
print(f"  {'-'*48}")

perf_saisons = {}
for s in SAISONS_ORDRE:
    idx = sai_test == s
    if idx.sum() == 0:
        continue
    r2_s, rmse_s, mae_s = calculer_metriques(y_test[idx], y_pred_test[idx])
    perf_saisons[s] = {'r2': r2_s, 'rmse': rmse_s, 'mae': mae_s, 'n': int(idx.sum())}
    print(f"  {s:<12} {r2_s:>8.4f} {rmse_s:>10.4f} {mae_s:>10.4f} {idx.sum():>5}")

if perf_saisons:
    saison_faible = min(perf_saisons, key=lambda s: perf_saisons[s]['r2'])
    saison_forte  = max(perf_saisons, key=lambda s: perf_saisons[s]['r2'])
    print(f"\n  Meilleure saison : {saison_forte} (R2={perf_saisons[saison_forte]['r2']:.4f})")
    print(f"  Saison critique  : {saison_faible} (R2={perf_saisons[saison_faible]['r2']:.4f})")
    if perf_saisons[saison_faible]['r2'] < r2_te - 0.10:
        print(f"\n  [!] BIAIS SAISONNIER detecte sur '{saison_faible}'.")
        print("      -> Ajouter des indicateurs saisonniers one-hot")
        print("      -> Envisager un modele specifique a cette saison (stacking)")
        print("      -> Verifier si des variables cles manquent en cette periode")

# ==============================================================
# ETAPE 11 : VALIDATION CROISEE K-FOLD (K=5)
# ==============================================================
print("\n" + "-" * 65)
print("  VALIDATION CROISEE (5-Fold, ensemble complet)")
print("-" * 65)

params_cv = dict(PARAMS_XGBOOST)
params_cv['n_estimators'] = best_iter + 1
modele_cv = xgb.XGBRegressor(**params_cv)

kf = KFold(n_splits=5, shuffle=True, random_state=GRAINE)

cv_r2   = cross_val_score(modele_cv, X, y, cv=kf, scoring='r2')
cv_rmse = np.sqrt(-cross_val_score(modele_cv, X, y, cv=kf,
                                    scoring='neg_mean_squared_error'))
cv_mae  = -cross_val_score(modele_cv, X, y, cv=kf,
                            scoring='neg_mean_absolute_error')

print(f"\n  R2   : {cv_r2.mean():.4f} +/- {cv_r2.std():.4f}")
print(f"  RMSE : {cv_rmse.mean():.4f} +/- {cv_rmse.std():.4f}")
print(f"  MAE  : {cv_mae.mean():.4f} +/- {cv_mae.std():.4f}")
print(f"\n  R2 par fold : {[f'{v:.3f}' for v in cv_r2]}")

if cv_r2.std() > 0.05:
    print(f"\n  [!] Variance elevee entre folds (sigma={cv_r2.std():.4f})")
    print("      -> Instabilite du modele selon la partition des donnees.")
    print("      -> Envisager TimeSeriesSplit pour respecter l'ordre chronologique.")


# ==============================================================
# ETAPE 12 : SAUVEGARDE DES PREDICTIONS
# ==============================================================
print("\n[->] Sauvegarde des resultats...")

residus_test = y_test - y_pred_test

df_export = pd.DataFrame({
    f'{VARIABLE_CIBLE}_Reel'   : y_test,
    f'{VARIABLE_CIBLE}_Predit' : y_pred_test,
    'Residu'                   : residus_test,
    'Erreur_Absolue'           : np.abs(residus_test),
    'Erreur_Relative_pct'      : np.abs(residus_test) / (np.abs(y_test) + 1e-8) * 100,
    'Saison'                   : sai_test,
})
chemin_excel = os.path.join(DOSSIER_RESULTATS, 'predictions_xgboost.xlsx')
df_export.to_excel(chemin_excel, index=False, engine='openpyxl')
print(f"[OK] Predictions sauvegardees : {chemin_excel}")

# ==============================================================
# ETAPE 14 : VISUALISATIONS
# ==============================================================
print("\n[->] Generation des visualisations...")

saisons_presentes = [s for s in SAISONS_ORDRE if np.sum(sai_test == s) > 0]

# ── Figure 1 : Tableau de bord principal (2x2) ──────────────────
fig, axes = plt.subplots(2, 2, figsize=(14, 11))
fig.suptitle(
    f"Modele XGBoost -- Prediction de la Dose AL2SO4\n"
    f"Station de Sidi Khelifa (2018-2019)  |  "
    f"R2={r2_te:.4f}  RMSE={rmse_te:.4f}  MAE={mae_te:.4f}",
    fontsize=13, fontweight='bold'
)

# 1a : Predit vs Reel (scatter)
ax = axes[0, 0]
for s in saisons_presentes:
    idx = sai_test == s
    ax.scatter(y_test[idx], y_pred_test[idx],
               color=COULEURS_SAISONS[s], alpha=0.65, s=22,
               label=s, edgecolors='none')
lim_min = min(y_test.min(), y_pred_test.min()) * 0.97
lim_max = max(y_test.max(), y_pred_test.max()) * 1.03
ax.plot([lim_min, lim_max], [lim_min, lim_max],
        'k--', linewidth=1.2, label='Ideal (y=x)')
ax.set_xlabel(f'{VARIABLE_CIBLE} Reel (mg/L)', fontsize=10)
ax.set_ylabel(f'{VARIABLE_CIBLE} Predit (mg/L)', fontsize=10)
ax.set_title('Valeurs Predites vs Reelles', fontsize=11, fontweight='bold')
ax.legend(fontsize=8, loc='upper left')
ax.set_facecolor('#F8F9FA')
ax.grid(True, linestyle='--', alpha=0.5)
ax.annotate(f"R2 = {r2_te:.4f}", xy=(0.97, 0.05), xycoords='axes fraction',
            ha='right', fontsize=9,
            bbox=dict(boxstyle='round', facecolor='white', alpha=0.8))

# 1b : Residus vs Valeurs predites
ax = axes[0, 1]
for s in saisons_presentes:
    idx = sai_test == s
    ax.scatter(y_pred_test[idx], residus_test[idx],
               color=COULEURS_SAISONS[s], alpha=0.65, s=22,
               label=s, edgecolors='none')
ax.axhline(0, color='black', linewidth=1.2, linestyle='--')
sigma_res = residus_test.std()
ax.axhline(+2 * sigma_res, color='#E74C3C', linewidth=0.9,
           linestyle=':', label=f'+/-2sigma ({2*sigma_res:.2f})')
ax.axhline(-2 * sigma_res, color='#E74C3C', linewidth=0.9, linestyle=':')
ax.set_xlabel(f'{VARIABLE_CIBLE} Predit (mg/L)', fontsize=10)
ax.set_ylabel('Residu (Reel - Predit)', fontsize=10)
ax.set_title('Analyse des Residus', fontsize=11, fontweight='bold')
ax.legend(fontsize=8, loc='upper right')
ax.set_facecolor('#F8F9FA')
ax.grid(True, linestyle='--', alpha=0.5)

# 1c : Courbe d'apprentissage (early stopping)
ax = axes[1, 0]
iters = np.arange(1, len(rmse_tr_curve) + 1)
ax.plot(iters, rmse_tr_curve,  color='#3498DB', linewidth=1.4, label='RMSE Train')
ax.plot(iters, rmse_val_curve, color='#E74C3C', linewidth=1.4, label='RMSE Validation')
ax.axvline(best_iter + 1, color='#2ECC71', linewidth=1.2, linestyle='--',
           label=f'Meilleure iteration ({best_iter + 1})')
ax.set_xlabel("Nombre d'iterations (arbres)", fontsize=10)
ax.set_ylabel('RMSE', fontsize=10)
ax.set_title("Courbe d'Apprentissage (Early Stopping)", fontsize=11, fontweight='bold')
ax.legend(fontsize=9)
ax.set_facecolor('#F8F9FA')
ax.grid(True, linestyle='--', alpha=0.5)

# 1d : Distribution des residus
ax = axes[1, 1]
n_bins = min(30, int(np.sqrt(len(residus_test))))
ax.hist(residus_test, bins=n_bins, color='#8E44AD', alpha=0.75,
        edgecolor='white', linewidth=0.5)
ax.axvline(0, color='black', linewidth=1.2, linestyle='--', label='Zero')
ax.axvline(residus_test.mean(), color='#E74C3C', linewidth=1.2, linestyle='-',
           label=f'Moyenne ({residus_test.mean():.3f})')
ax.set_xlabel('Residu (mg/L)', fontsize=10)
ax.set_ylabel('Frequence', fontsize=10)
ax.set_title('Distribution des Residus', fontsize=11, fontweight='bold')
ax.legend(fontsize=9)
ax.set_facecolor('#F8F9FA')
ax.grid(True, linestyle='--', alpha=0.5)
ax.annotate(f"sigma = {sigma_res:.4f}", xy=(0.97, 0.93),
            xycoords='axes fraction', ha='right', fontsize=9,
            bbox=dict(boxstyle='round', facecolor='white', alpha=0.8))

plt.tight_layout()
chemin_fig1 = os.path.join(DOSSIER_RESULTATS, 'xgboost_tableau_de_bord.png')
plt.savefig(chemin_fig1, dpi=150, bbox_inches='tight', facecolor='white')
plt.close()
print(f"  [OK] Tableau de bord : {chemin_fig1}")


# ── Figure 3 : Analyse saisonniere ──────────────────────────────
fig, axes = plt.subplots(1, 2, figsize=(13, 5))
fig.suptitle('Analyse Saisonniere des Performances (Ensemble de Test)',
             fontsize=12, fontweight='bold')

# Boxplot des residus par saison
ax = axes[0]
donnees_bp = [residus_test[sai_test == s] for s in saisons_presentes]
bp = ax.boxplot(donnees_bp, labels=saisons_presentes, patch_artist=True,
                medianprops=dict(color='black', linewidth=2))
for patch, s in zip(bp['boxes'], saisons_presentes):
    patch.set_facecolor(COULEURS_SAISONS[s])
    patch.set_alpha(0.8)
ax.axhline(0, color='black', linestyle='--', linewidth=1)
ax.set_ylabel('Residu (Reel - Predit) [mg/L]', fontsize=10)
ax.set_title('Distribution des Residus par Saison', fontsize=10, fontweight='bold')
ax.grid(True, linestyle='--', alpha=0.5)
ax.set_facecolor('#F8F9FA')

# Barplot R2 par saison
ax = axes[1]
r2_vals = [perf_saisons[s]['r2'] if s in perf_saisons else 0 for s in saisons_presentes]
bars = ax.bar(saisons_presentes, r2_vals,
              color=[COULEURS_SAISONS[s] for s in saisons_presentes],
              edgecolor='white', alpha=0.85)
ax.axhline(r2_te, color='#2C3E50', linestyle='--', linewidth=1.5,
           label=f'R2 Global = {r2_te:.4f}')
ax.set_ylim(0, 1.05)
ax.set_ylabel('R2', fontsize=10)
ax.set_title('R2 par Saison (Test)', fontsize=10, fontweight='bold')
ax.legend(fontsize=9)
ax.grid(True, axis='y', linestyle='--', alpha=0.5)
ax.set_facecolor('#F8F9FA')
for bar, val in zip(bars, r2_vals):
    ax.text(bar.get_x() + bar.get_width() / 2, val + 0.01,
            f'{val:.3f}', ha='center', fontsize=9, fontweight='bold')

plt.tight_layout()
chemin_fig3 = os.path.join(DOSSIER_RESULTATS, 'xgboost_analyse_saisonniere.png')
plt.savefig(chemin_fig3, dpi=150, bbox_inches='tight', facecolor='white')
plt.close()
print(f"  [OK] Analyse saisonniere : {chemin_fig3}")

# ── Figure 4 : Serie test (Predit vs Reel) ──────────────────────
fig, ax = plt.subplots(figsize=(14, 5))
ax.plot(np.arange(len(y_test)), y_test,
        color='#2C3E50', linewidth=1.2, alpha=0.9, label='Reel', zorder=2)
ax.plot(np.arange(len(y_test)), y_pred_test,
        color='#E74C3C', linewidth=1.2, alpha=0.85, linestyle='--',
        label='Predit XGBoost', zorder=3)
ax.fill_between(np.arange(len(y_test)), y_test, y_pred_test,
                alpha=0.2, color='#E74C3C', label='Ecart')
ax.set_xlabel('Index echantillons Test (ordre aleatoire)', fontsize=10)
ax.set_ylabel(f'{VARIABLE_CIBLE} (mg/L)', fontsize=10)
ax.set_title(f'Predictions vs Valeurs Reelles -- Ensemble de Test\n'
             f'R2={r2_te:.4f}  |  RMSE={rmse_te:.4f}  |  MAE={mae_te:.4f}',
             fontsize=11, fontweight='bold')
ax.legend(fontsize=9)
ax.grid(True, linestyle='--', alpha=0.4)
ax.set_facecolor('#F8F9FA')
plt.tight_layout()
chemin_fig4 = os.path.join(DOSSIER_RESULTATS, 'xgboost_serie_test.png')
plt.savefig(chemin_fig4, dpi=150, bbox_inches='tight', facecolor='white')
plt.close()
print(f"  [OK] Serie temporelle test : {chemin_fig4}")

# ==============================================================
# ETAPE 15 : RAPPORT TEXTUEL COMPLET
# ==============================================================
chemin_rapport = os.path.join(DOSSIER_RESULTATS, 'rapport_xgboost.txt')
with open(chemin_rapport, 'w', encoding='utf-8') as f:
    f.write("=" * 65 + "\n")
    f.write("   RAPPORT DU MODELE XGBOOST\n")
    f.write("   Station de Sidi Khelifa -- Prediction AL2SO4\n")
    f.write("=" * 65 + "\n\n")
    f.write(f"  Base de donnees filtree : {FICHIER_FILTRE}\n")
    f.write(f"  Echantillons utilises   : {len(X)}\n")
    f.write(f"  Features totales        : {len(FEATURES)}\n\n")

    f.write("-" * 65 + "\n")
    f.write("  CONFIGURATION DE L'EXPERIENCE\n")
    f.write("-" * 65 + "\n")
    f.write(f"  Train : {len(X_train)} ({len(X_train)/len(X)*100:.1f}%)\n")
    f.write(f"  Test  : {len(X_test)} ({len(X_test)/len(X)*100:.1f}%)\n")
    f.write("  Stratification : par saison (Hiver/Printemps/Ete/Automne)\n")
    f.write("  Early stopping : 50 rounds sans amelioration\n")
    f.write(f"  Meilleure iteration : {best_iter + 1}\n\n")

    f.write("-" * 65 + "\n")
    f.write("  METRIQUES GLOBALES\n")
    f.write("-" * 65 + "\n")
    f.write(f"  {'Metrique':<10} {'Train':>12} {'Test':>12}\n")
    f.write(f"  {'-'*36}\n")
    f.write(f"  {'R2':<10} {r2_tr:>12.4f} {r2_te:>12.4f}\n")
    f.write(f"  {'RMSE':<10} {rmse_tr:>12.4f} {rmse_te:>12.4f}\n")
    f.write(f"  {'MAE':<10} {mae_tr:>12.4f} {mae_te:>12.4f}\n\n")

    f.write("-" * 65 + "\n")
    f.write("  PERFORMANCES PAR SAISON (TEST)\n")
    f.write("-" * 65 + "\n")
    f.write(f"  {'Saison':<12} {'R2':>8} {'RMSE':>10} {'MAE':>10} {'N':>5}\n")
    f.write(f"  {'-'*48}\n")
    for s in SAISONS_ORDRE:
        if s in perf_saisons:
            p = perf_saisons[s]
            f.write(f"  {s:<12} {p['r2']:>8.4f} {p['rmse']:>10.4f} "
                    f"{p['mae']:>10.4f} {p['n']:>5}\n")

    f.write("\n" + "-" * 65 + "\n")
    f.write("  VALIDATION CROISEE (5-Fold)\n")
    f.write("-" * 65 + "\n")
    f.write(f"  R2   : {cv_r2.mean():.4f} +/- {cv_r2.std():.4f}\n")
    f.write(f"  RMSE : {cv_rmse.mean():.4f} +/- {cv_rmse.std():.4f}\n")
    f.write(f"  MAE  : {cv_mae.mean():.4f} +/- {cv_mae.std():.4f}\n\n")

    f.write("-" * 65 + "\n")
    f.write("  DIAGNOSTIC\n")
    f.write("-" * 65 + "\n")
    f.write(f"  {diagnostic}\n")
    for c in conseils:
        f.write(f"  {c}\n")

    f.write("\n" + "-" * 65 + "\n")
    f.write("  PISTES D'AMELIORATION\n")
    f.write("-" * 65 + "\n")
    ameliorations = [
        "1. TUNING DES HYPERPARAMETRES (Optuna / GridSearchCV)",
        "   -> max_depth        in [3, 4, 5, 6, 7]",
        "   -> learning_rate    in [0.01, 0.03, 0.05, 0.1]",
        "   -> subsample        in [0.6, 0.7, 0.8, 0.9]",
        "   -> colsample_bytree in [0.6, 0.7, 0.8, 0.9]",
        "   -> reg_alpha        in [0.0, 0.1, 0.5, 1.0]",
        "",
        "2. FEATURE ENGINEERING AVANCE",
        "   -> Moyennes mobiles : rolling_mean(7j), rolling_std(7j)",
        "   -> Interactions : TUR x SC, TUR / DO",
        "   -> Variables dummy pour chaque saison",
        "   -> Tendance lineaire (index temporel normalise)",
        "",
        "3. VALIDATION CROISEE TEMPORELLE",
        "   -> Remplacer KFold par TimeSeriesSplit pour respecter",
        "      l'ordre chronologique et eviter la fuite future->passe",
        "",
        "4. ENSEMBLAGE (STACKING)",
        "   -> Combiner XGBoost avec LightGBM et CatBoost",
        "   -> Ou entrainer un modele par saison (experts saisonniers)",
        "",
        "5. GESTION DES OUTLIERS",
        "   -> Identifier les echantillons avec residu > 3*sigma",
        "   -> Re-entrainer apres suppression des outliers extremes",
    ]
    for ligne in ameliorations:
        f.write(f"  {ligne}\n")

    f.write("\n" + "=" * 65 + "\n")
    f.write("  Rapport genere avec succes.\n")
    f.write("=" * 65 + "\n")

print(f"  [OK] Rapport textuel : {chemin_rapport}")

# ==============================================================
# RESUME FINAL
# ==============================================================
print("\n" + "=" * 65)
print("  RESUME FINAL")
print("=" * 65)
print(f"\n  R2   Test : {r2_te:.4f}    R2   Train : {r2_tr:.4f}")
print(f"  RMSE Test : {rmse_te:.4f}    RMSE Train : {rmse_tr:.4f}")
print(f"  MAE  Test : {mae_te:.4f}    MAE  Train : {mae_tr:.4f}")
print(f"\n  Validation croisee 5-Fold : R2 = {cv_r2.mean():.4f} +/- {cv_r2.std():.4f}")
print(f"\n  Diagnostic : {diagnostic}")
print(f"\n  Fichiers generes dans '{DOSSIER_RESULTATS}/' :")
for nom in ['predictions_xgboost.xlsx', 'xgboost_tableau_de_bord.png',
            'xgboost_analyse_saisonniere.png',
            'xgboost_serie_test.png', 'rapport_xgboost.txt']:
    print(f"    -> {nom}")
print("\n" + "=" * 65)
print("  MODELE XGBOOST TERMINE AVEC SUCCES")
print("=" * 65)
