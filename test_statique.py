# =============================================================================
# TEST STATIQUE — 30% DE LA BASE DE DONNEES ORIGINALE
# Source : SIDI KHELIFA DATA-2018-2019.xlsx
# Affichage : Valeur Reelle vs Valeur Predite vs Erreur
# Pipeline complet : Filtrage ondelettes -> XGBoost -> Evaluation
# =============================================================================

import pandas as pd
import numpy as np
import pywt
import warnings
warnings.filterwarnings('ignore')
import os

from sklearn.model_selection import train_test_split
from sklearn.metrics import r2_score, mean_squared_error, mean_absolute_error
import xgboost as xgb

# ==============================================================
# CONFIGURATION
# ==============================================================
FICHIER_SOURCE   = "SIDI KHELIFA DATA-2018-2019.xlsx"
VARIABLES_ENTREE = ['TUR', 'TE', 'pH', 'SC', 'DO']
VARIABLE_CIBLE   = 'AL2SO4'
GRAINE           = 42
SAISONS_ORDRE    = ['Hiver', 'Printemps', 'Ete', 'Automne']

print("=" * 75)
print("  TEST STATIQUE — 30% BASE DE DONNEES ORIGINALE")
print("  Station de Sidi Khelifa | Modele XGBoost | Dose AL2SO4")
print("=" * 75)

# ==============================================================
# ETAPE 1 : CHARGEMENT DES DONNEES ORIGINALES
# ==============================================================
print(f"\n[1] Chargement : {FICHIER_SOURCE}")
df = pd.read_excel(FICHIER_SOURCE, engine='openpyxl')

# Reconstruction de la date
df['Date'] = pd.to_datetime({
    'day': df['DD'], 'month': df['MM'], 'year': df['YY']
}, errors='coerce')

# Conversion numerique et interpolation des valeurs manquantes
cols_util = VARIABLES_ENTREE + [VARIABLE_CIBLE]
for col in cols_util:
    df[col] = pd.to_numeric(df[col], errors='coerce')
df[cols_util] = df[cols_util].interpolate(method='linear', limit_direction='both')
df.dropna(subset=cols_util, inplace=True)
df.reset_index(drop=True, inplace=True)

print(f"    {len(df)} echantillons charges  |  Periode : "
      f"{df['Date'].min().strftime('%d/%m/%Y')} -> {df['Date'].max().strftime('%d/%m/%Y')}")

# ==============================================================
# ETAPE 2 : FILTRAGE PAR ONDELETTES (db4, niveau 3, soft)
# ==============================================================
print("\n[2] Filtrage par ondelettes (db4 | niveau 3 | soft thresholding)...")

def wavelet_denoising(signal, wavelet='db4', level=3):
    signal = np.array(signal, dtype=float)
    n      = len(signal)
    coeffs = pywt.wavedec(signal, wavelet=wavelet, level=level, mode='symmetric')
    sigma  = np.median(np.abs(coeffs[-1])) / 0.6745
    N      = len(coeffs[-1])
    if N == 0 or sigma == 0:
        return signal
    seuil  = sigma * np.sqrt(2 * np.log(N))
    coeffs_f = [coeffs[0]] + [pywt.threshold(c, value=seuil, mode='soft')
                               for c in coeffs[1:]]
    signal_f = pywt.waverec(coeffs_f, wavelet=wavelet, mode='symmetric')
    if len(signal_f) > n:
        signal_f = signal_f[:n]
    elif len(signal_f) < n:
        signal_f = np.pad(signal_f, (0, n - len(signal_f)), mode='edge')
    return signal_f

for var in VARIABLES_ENTREE:
    df[f'{var}_f'] = wavelet_denoising(df[var].values)
    rmse_f = np.sqrt(np.mean((df[var].values - df[f'{var}_f'].values) ** 2))
    print(f"    {var:4s} -> {var}_f  |  RMSE bruit extrait = {rmse_f:.4f}")

FEATURES_FILTREES = [f'{v}_f' for v in VARIABLES_ENTREE]

# ==============================================================
# ETAPE 3 : SAISONNALITE ET FEATURES TEMPORELLES
# ==============================================================
print("\n[3] Ajout features temporelles et saisonnalieres...")

df['mois']       = df['Date'].dt.month
df['jour_annee'] = df['Date'].dt.dayofyear

def get_saison(m):
    if m in [12, 1, 2]:   return 'Hiver'
    elif m in [3, 4, 5]:  return 'Printemps'
    elif m in [6, 7, 8]:  return 'Ete'
    else:                 return 'Automne'

df['saison']   = df['mois'].apply(get_saison)
df['mois_sin'] = np.sin(2 * np.pi * df['mois'] / 12)
df['mois_cos'] = np.cos(2 * np.pi * df['mois'] / 12)

# ==============================================================
# ETAPE 4 : FEATURES RETARDEES (LAG j-1, j-2, j-3)
# ==============================================================
print("[4] Ajout features lag (j-1, j-2, j-3)...")

for var in FEATURES_FILTREES:
    df[f'{var}_lag1'] = df[var].shift(1)
    df[f'{var}_lag2'] = df[var].shift(2)
    df[f'{var}_lag3'] = df[var].shift(3)

# Supprimer uniquement sur les colonnes utiles
lag_cols = [f'{v}_lag{l}' for v in FEATURES_FILTREES for l in [1, 2, 3]]
cols_check = FEATURES_FILTREES + [VARIABLE_CIBLE] + lag_cols + \
             ['mois', 'jour_annee', 'saison', 'mois_sin', 'mois_cos']
df.dropna(subset=cols_check, inplace=True)
df.reset_index(drop=True, inplace=True)

print(f"    {len(df)} echantillons apres suppression des NaN (3 lags).")

# ==============================================================
# ETAPE 5 : CONSTRUCTION DE LA MATRICE X ET DU VECTEUR y
# ==============================================================
FEATURES = (FEATURES_FILTREES +
            [f'{v}_lag1' for v in FEATURES_FILTREES] +
            [f'{v}_lag2' for v in FEATURES_FILTREES] +
            [f'{v}_lag3' for v in FEATURES_FILTREES] +
            ['mois_sin', 'mois_cos', 'jour_annee'])

X       = df[FEATURES].values
y       = df[VARIABLE_CIBLE].values
saisons = df['saison'].values
dates   = df['Date'].values

# Conserver les valeurs BRUTES pour l'affichage final
df_affichage = df[['Date', 'saison'] + VARIABLES_ENTREE + [VARIABLE_CIBLE]].copy()

# ==============================================================
# ETAPE 6 : SEPARATION TRAIN (70%) / TEST (30%) — STRATIFIEE
# ==============================================================
print("\n[5] Separation Train/Test : 70% / 30% (stratifie par saison)...")

indices = np.arange(len(X))
(X_train, X_test,
 y_train, y_test,
 sai_train, sai_test,
 idx_train, idx_test) = train_test_split(
    X, y, saisons, indices,
    test_size=0.30,
    random_state=GRAINE,
    stratify=saisons,
)

print(f"    Train : {len(X_train)} echantillons ({len(X_train)/len(X)*100:.1f}%)")
print(f"    Test  : {len(X_test)} echantillons  ({len(X_test)/len(X)*100:.1f}%)")

# ==============================================================
# ETAPE 7 : ENTRAINEMENT XGBOOST SUR LES 70%
# ==============================================================
print("\n[6] Entrainement XGBoost sur les 70%...")

PARAMS = dict(
    n_estimators=1000, max_depth=5, learning_rate=0.05,
    subsample=0.80,    colsample_bytree=0.80,
    reg_alpha=0.10,    reg_lambda=1.00,
    min_child_weight=3, gamma=0.10,
    random_state=GRAINE, n_jobs=-1,
)

X_tr, X_val, y_tr, y_val = train_test_split(
    X_train, y_train, test_size=0.15, random_state=GRAINE)

modele = xgb.XGBRegressor(**PARAMS, early_stopping_rounds=50)
modele.fit(X_tr, y_tr,
           eval_set=[(X_tr, y_tr), (X_val, y_val)],
           verbose=False)

print(f"    Modele entraine | Meilleure iteration : {modele.best_iteration + 1}")

# ==============================================================
# ETAPE 8 : PREDICTION SUR LES 30% TEST
# ==============================================================
y_pred = modele.predict(X_test)

# Recuperer les donnees originales pour les echantillons test
df_test = df_affichage.iloc[idx_test].copy()
df_test['AL2SO4_Predit'] = np.round(y_pred, 4)
df_test['AL2SO4_Reel']   = np.round(y_test, 4)
df_test['Erreur']        = np.round(y_test - y_pred, 4)
df_test['Erreur_Abs']    = np.round(np.abs(y_test - y_pred), 4)
df_test['Erreur_Rel_%']  = np.round(np.abs(y_test - y_pred) / (np.abs(y_test) + 1e-8) * 100, 2)
df_test = df_test.sort_values('Date').reset_index(drop=True)
df_test.index = df_test.index + 1   # commence a 1

# ==============================================================
# ETAPE 9 : AFFICHAGE DU TABLEAU COMPLET
# ==============================================================
print()
print("=" * 110)
print("  RESULTATS — TEST STATIQUE SUR LES 30%")
print("  Valeurs brutes originales (SIDI KHELIFA DATA-2018-2019)")
print("=" * 110)

entete = (f"{'N°':>3} | {'Date':<11}| {'Saison':<10}|"
          f" {'TUR':>7} | {'TE':>6} | {'pH':>5} | {'SC':>6} | {'DO':>5} |"
          f" {'AL2SO4 Reel':>12} | {'AL2SO4 Predit':>13} | {'Erreur':>8} | {'|Erreur|':>8} | {'Err%':>6}")
print(entete)
print("-" * 110)

def qualite_icone(err_abs):
    if err_abs <= 0.5:   return "[++]"
    elif err_abs <= 1.0: return "[+ ]"
    elif err_abs <= 2.0: return "[  ]"
    elif err_abs <= 3.0: return "[-  ]"
    else:                return "[--]"

for i, row in df_test.iterrows():
    date_str = pd.Timestamp(row['Date']).strftime('%d/%m/%Y')
    icone    = qualite_icone(row['Erreur_Abs'])
    print(f"{i:>3} | {date_str:<11}| {row['saison']:<10}|"
          f" {row['TUR']:>7.2f} | {row['TE']:>6.2f} | {row['pH']:>5.2f} |"
          f" {row['SC']:>6.0f} | {row['DO']:>5.2f} |"
          f" {row['AL2SO4_Reel']:>12.4f} | {row['AL2SO4_Predit']:>13.4f} |"
          f" {row['Erreur']:>+8.4f} | {row['Erreur_Abs']:>8.4f} | {row['Erreur_Rel_%']:>5.2f}%"
          f"  {icone}")

print("-" * 110)

# Ligne totaux/moyennes
print(f"{'MOY':>3} | {'':>11}| {'':>10}|"
      f" {df_test['TUR'].mean():>7.2f} | {df_test['TE'].mean():>6.2f} |"
      f" {df_test['pH'].mean():>5.2f} | {df_test['SC'].mean():>6.0f} |"
      f" {df_test['DO'].mean():>5.2f} |"
      f" {df_test['AL2SO4_Reel'].mean():>12.4f} | {df_test['AL2SO4_Predit'].mean():>13.4f} |"
      f" {df_test['Erreur'].mean():>+8.4f} | {df_test['Erreur_Abs'].mean():>8.4f} |"
      f" {df_test['Erreur_Rel_%'].mean():>5.2f}%")

print("=" * 110)
print("  Legende qualite : [++] Excellent (err<=0.5)  [+ ] Bon (err<=1.0)"
      "  [  ] Acceptable (err<=2.0)  [- ] Faible (err<=3.0)  [--] Mauvais (err>3.0)")
print("=" * 110)

# ==============================================================
# ETAPE 10 : METRIQUES DE PERFORMANCE
# ==============================================================
r2   = r2_score(y_test, y_pred)
rmse = float(np.sqrt(mean_squared_error(y_test, y_pred)))
mae  = float(mean_absolute_error(y_test, y_pred))

print()
print("=" * 55)
print("  METRIQUES DE PERFORMANCE — ENSEMBLE TEST (30%)")
print("=" * 55)
print(f"  Echantillons testes          : {len(y_test)}")
print(f"  Plage AL2SO4 reelle          : [{y_test.min():.3f} ; {y_test.max():.3f}] mg/L")
print()
print(f"  R2  (coefficient det.)       : {r2:.4f}")
print(f"  RMSE (racine MSE)            : {rmse:.4f} mg/L")
print(f"  MAE  (erreur abs. moy.)      : {mae:.4f} mg/L")
print(f"  Erreur relative moyenne      : {df_test['Erreur_Rel_%'].mean():.2f} %")
print()
print(f"  Repartition des erreurs :")
niveaux = [
    ("Excellent  |err| <= 0.5 mg/L", df_test['Erreur_Abs'] <= 0.5),
    ("Bon        |err| <= 1.0 mg/L", (df_test['Erreur_Abs'] > 0.5) & (df_test['Erreur_Abs'] <= 1.0)),
    ("Acceptable |err| <= 2.0 mg/L", (df_test['Erreur_Abs'] > 1.0) & (df_test['Erreur_Abs'] <= 2.0)),
    ("Faible     |err| <= 3.0 mg/L", (df_test['Erreur_Abs'] > 2.0) & (df_test['Erreur_Abs'] <= 3.0)),
    ("Mauvais    |err|  > 3.0 mg/L", df_test['Erreur_Abs'] > 3.0),
]
for label, cond in niveaux:
    n   = int(cond.sum())
    pct = n / len(df_test) * 100
    bar = '#' * int(pct / 2)
    print(f"    {label} : {n:3d} ({pct:5.1f}%)  {bar}")

# ==============================================================
# ETAPE 11 : BILAN PAR SAISON
# ==============================================================
print()
print("=" * 60)
print("  BILAN PAR SAISON — TEST")
print("=" * 60)
print(f"  {'Saison':<12} {'N':>4}  {'R2':>8}  {'RMSE':>8}  {'MAE':>8}  {'Err%':>8}")
print(f"  {'-'*56}")
for s in SAISONS_ORDRE:
    mask = df_test['saison'] == s
    if mask.sum() == 0:
        continue
    y_r = df_test.loc[mask, 'AL2SO4_Reel'].values
    y_p = df_test.loc[mask, 'AL2SO4_Predit'].values
    r2_s   = r2_score(y_r, y_p)
    rmse_s = float(np.sqrt(mean_squared_error(y_r, y_p)))
    mae_s  = float(mean_absolute_error(y_r, y_p))
    err_s  = df_test.loc[mask, 'Erreur_Rel_%'].mean()
    print(f"  {s:<12} {mask.sum():>4}  {r2_s:>8.4f}  {rmse_s:>8.4f}  {mae_s:>8.4f}  {err_s:>7.2f}%")
print("=" * 60)

# ==============================================================
# ETAPE 12 : SAUVEGARDE EXCEL
# ==============================================================
os.makedirs("resultats_modele", exist_ok=True)
chemin_excel = os.path.join("resultats_modele", "test_statique_30pct.xlsx")

df_export = df_test.copy()
df_export.index.name = 'N'
df_export = df_export.rename(columns={
    'Date'          : 'Date',
    'saison'        : 'Saison',
    'TUR'           : 'TUR_brut (NTU)',
    'TE'            : 'TE_brut (C)',
    'pH'            : 'pH_brut',
    'SC'            : 'SC_brut (uS/cm)',
    'DO'            : 'DO_brut (mg/L)',
    'AL2SO4'        : 'AL2SO4_Brut',
    'AL2SO4_Reel'   : 'AL2SO4_Reel (mg/L)',
    'AL2SO4_Predit' : 'AL2SO4_Predit (mg/L)',
    'Erreur'        : 'Erreur (Reel-Predit)',
    'Erreur_Abs'    : '|Erreur| (mg/L)',
    'Erreur_Rel_%'  : 'Erreur_Relative (%)',
})
df_export = df_export.drop(columns=['AL2SO4_Brut'], errors='ignore')
df_export.to_excel(chemin_excel, engine='openpyxl')

print(f"\n[OK] Fichier Excel sauvegarde : {chemin_excel}")
print(f"[OK] {len(df_test)} lignes exportees.")
print()
print("=" * 75)
print("  TEST STATIQUE TERMINE")
print("=" * 75)
