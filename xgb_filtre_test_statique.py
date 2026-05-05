# =============================================================================
# XGBoost AVEC FILTRAGE — TEST STATIQUE 30%  (5 variables filtrées)
# Affichage : Date | Valeurs brutes | AL2SO4 Réel | Prédit | Erreur
# Source : SIDI KHELIFA DATA_FILTREE.xlsx + DATA-2018-2019.xlsx
# =============================================================================
import pandas as pd, numpy as np, os, warnings
warnings.filterwarnings('ignore')
from sklearn.model_selection import train_test_split
from sklearn.metrics import r2_score, mean_squared_error, mean_absolute_error
import xgboost as xgb

FICHIER_FILTRE = "SIDI KHELIFA DATA_FILTREE.xlsx"
FICHIER_BRUT   = "SIDI KHELIFA DATA-2018-2019.xlsx"
VARS_MODELE    = ['pH_filtre', 'TE_filtre', 'SC_filtre', 'TUR_filtre', 'DO_filtre']
VARIABLE_CIBLE = 'AL2SO4'
VARS_BRUTES    = ['TUR', 'TE', 'pH', 'SC', 'DO']
GRAINE         = 42
SAISONS_ORDRE  = ['Hiver', 'Printemps', 'Ete', 'Automne']
DOSSIER        = "resultats_modele"
os.makedirs(DOSSIER, exist_ok=True)

print("="*75)
print(" TEST STATIQUE — XGBoost FILTRE — 5 Variables filtrées")
print(" Valeur Reelle vs Valeur Predite vs Erreur (30% test)")
print("="*75)

# ── Chargement données filtrées ──────────────────────────────────
df = pd.read_excel(FICHIER_FILTRE, engine='openpyxl')
cols_lower = {c.lower(): c for c in df.columns}
df['Date'] = pd.to_datetime({'day': df[cols_lower['dd']],
                              'month': df[cols_lower['mm']],
                              'year':  df[cols_lower['yy']]}, errors='coerce')
# Charger les valeurs brutes pour l'affichage
df_brut = pd.read_excel(FICHIER_BRUT, engine='openpyxl')
df_brut['Date'] = pd.to_datetime({'day': df_brut['DD'],
                                   'month': df_brut['MM'],
                                   'year':  df_brut['YY']}, errors='coerce')
for col in VARS_BRUTES + [VARIABLE_CIBLE]:
    df_brut[col] = pd.to_numeric(df_brut[col], errors='coerce')
df_brut = df_brut[['Date'] + VARS_BRUTES].set_index('Date')

df['mois']       = df['Date'].dt.month
df['jour_annee'] = df['Date'].dt.dayofyear

def get_saison(m):
    if m in [12,1,2]: return 'Hiver'
    elif m in [3,4,5]: return 'Printemps'
    elif m in [6,7,8]: return 'Ete'
    else: return 'Automne'

df['saison']   = df['mois'].apply(get_saison)
df['mois_sin'] = np.sin(2*np.pi*df['mois']/12)
df['mois_cos'] = np.cos(2*np.pi*df['mois']/12)

for v in VARS_MODELE:
    for l in [1,2,3]:
        df[f'{v}_lag{l}'] = df[v].shift(l)

lag_cols = [f'{v}_lag{l}' for v in VARS_MODELE for l in [1,2,3]]
FEATURES  = VARS_MODELE + lag_cols + ['mois_sin','mois_cos','jour_annee']
needed    = VARS_MODELE + [VARIABLE_CIBLE] + lag_cols + ['mois','jour_annee','saison','mois_sin','mois_cos']
df.dropna(subset=needed, inplace=True)
df.reset_index(drop=True, inplace=True)

# ── Split 70/30 ──────────────────────────────────────────────────
X, y, saisons = df[FEATURES].values, df[VARIABLE_CIBLE].values, df['saison'].values
dates         = df['Date'].values
indices       = np.arange(len(X))
(X_train, X_test, y_train, y_test,
 s_train, s_test, idx_train, idx_test) = train_test_split(
    X, y, saisons, indices, test_size=0.30, random_state=GRAINE, stratify=saisons)

# ── Entraînement ─────────────────────────────────────────────────
PARAMS = dict(n_estimators=1000, max_depth=5, learning_rate=0.05,
              subsample=0.8, colsample_bytree=0.8, reg_alpha=0.1,
              reg_lambda=1.0, min_child_weight=3, gamma=0.1,
              random_state=GRAINE, n_jobs=-1)
X_tr, X_val, y_tr, y_val = train_test_split(X_train, y_train, test_size=0.15, random_state=GRAINE)
modele = xgb.XGBRegressor(**PARAMS, early_stopping_rounds=50)
modele.fit(X_tr, y_tr, eval_set=[(X_tr,y_tr),(X_val,y_val)], verbose=False)
y_pred = modele.predict(X_test)

# ── Construction tableau résultats ───────────────────────────────
dates_test = pd.to_datetime(dates[idx_test])
df_res = pd.DataFrame({
    'Date'          : dates_test,
    'Saison'        : s_test,
    'AL2SO4_Reel'   : np.round(y_test, 4),
    'AL2SO4_Predit' : np.round(y_pred, 4),
    'Erreur'        : np.round(y_test - y_pred, 4),
    'Erreur_Abs'    : np.round(np.abs(y_test - y_pred), 4),
    'Erreur_Rel_pct': np.round(np.abs(y_test - y_pred)/(np.abs(y_test)+1e-8)*100, 2),
})
# Fusionner les valeurs brutes
df_res = df_res.set_index('Date')
for col in VARS_BRUTES:
    df_res[col] = df_brut[col]
df_res = df_res.reset_index().sort_values('Date').reset_index(drop=True)
df_res.index = df_res.index + 1

# ── Affichage console ────────────────────────────────────────────
def qualite(e):
    if e<=0.5: return "[++]"
    elif e<=1.0: return "[+ ]"
    elif e<=2.0: return "[  ]"
    elif e<=3.0: return "[-  ]"
    else: return "[--]"

print()
print(f"{'N':>3} | {'Date':<11}| {'Saison':<10}|"
      f" {'TUR':>7} | {'TE':>5} | {'pH':>5} | {'SC':>6} | {'DO':>5} |"
      f" {'Reel':>10} | {'Predit':>10} | {'Erreur':>8} | {'|Err|':>6} | {'Err%':>6}")
print("-"*108)
for i, row in df_res.iterrows():
    d = pd.Timestamp(row['Date']).strftime('%d/%m/%Y')
    tur = row.get('TUR', float('nan'))
    te  = row.get('TE',  float('nan'))
    ph  = row.get('pH',  float('nan'))
    sc  = row.get('SC',  float('nan'))
    do  = row.get('DO',  float('nan'))
    print(f"{i:>3} | {d:<11}| {row['Saison']:<10}|"
          f" {tur:>7.2f} | {te:>5.1f} | {ph:>5.2f} | {sc:>6.0f} | {do:>5.2f} |"
          f" {row['AL2SO4_Reel']:>10.4f} | {row['AL2SO4_Predit']:>10.4f} |"
          f" {row['Erreur']:>+8.4f} | {row['Erreur_Abs']:>6.4f} | {row['Erreur_Rel_pct']:>5.2f}%"
          f"  {qualite(row['Erreur_Abs'])}")

print("-"*108)
print(f"{'MOY':>3} | {'':>11}| {'':>10}| {'':>7} | {'':>5} | {'':>5} | {'':>6} | {'':>5} |"
      f" {df_res['AL2SO4_Reel'].mean():>10.4f} | {df_res['AL2SO4_Predit'].mean():>10.4f} |"
      f" {df_res['Erreur'].mean():>+8.4f} | {df_res['Erreur_Abs'].mean():>6.4f} |"
      f" {df_res['Erreur_Rel_pct'].mean():>5.2f}%")
print("="*108)

# ── Métriques ────────────────────────────────────────────────────
r2   = r2_score(y_test, y_pred)
rmse = float(np.sqrt(mean_squared_error(y_test, y_pred)))
mae  = float(mean_absolute_error(y_test, y_pred))

print(f"\n  METRIQUES — TEST 30% ({len(y_test)} echantillons)")
print(f"  R2  : {r2:.4f}    RMSE : {rmse:.4f} mg/L    MAE : {mae:.4f} mg/L")
print(f"  Erreur relative moyenne : {df_res['Erreur_Rel_pct'].mean():.2f}%")

print(f"\n  Repartition des erreurs :")
for label, cond in [("Excellent  |err|<=0.5", df_res['Erreur_Abs']<=0.5),
                     ("Bon        |err|<=1.0", (df_res['Erreur_Abs']>0.5)&(df_res['Erreur_Abs']<=1.0)),
                     ("Acceptable |err|<=2.0", (df_res['Erreur_Abs']>1.0)&(df_res['Erreur_Abs']<=2.0)),
                     ("Faible     |err|<=3.0", (df_res['Erreur_Abs']>2.0)&(df_res['Erreur_Abs']<=3.0)),
                     ("Mauvais    |err|>3.0 ", df_res['Erreur_Abs']>3.0)]:
    n = int(cond.sum()); pct = n/len(df_res)*100
    print(f"    {label} : {n:3d} ({pct:5.1f}%)  {'#'*int(pct/2)}")

print(f"\n  Bilan par saison :")
rows_s = []
for s in SAISONS_ORDRE:
    mask = df_res['Saison'] == s
    if mask.sum() == 0: continue
    yr,yp = df_res.loc[mask,'AL2SO4_Reel'].values, df_res.loc[mask,'AL2SO4_Predit'].values
    r2s = r2_score(yr,yp); rmses=float(np.sqrt(mean_squared_error(yr,yp))); maes=float(mean_absolute_error(yr,yp))
    print(f"    {s:<12} n={mask.sum()}  R2={r2s:.4f}  RMSE={rmses:.4f}  MAE={maes:.4f}")
    rows_s.append({'Saison':s,'N':int(mask.sum()),'R2':round(r2s,4),'RMSE':round(rmses,4),'MAE':round(maes,4)})

# ── Sauvegarde ───────────────────────────────────────────────────
chemin = os.path.join(DOSSIER, 'xgb_filtre_test_statique.xlsx')
df_export = df_res[['Date','Saison'] + VARS_BRUTES +
                   ['AL2SO4_Reel','AL2SO4_Predit','Erreur','Erreur_Abs','Erreur_Rel_pct']].copy()
metriques_global = pd.DataFrame({'Metrique':['R2','RMSE','MAE'],
                                  'Train':['-','-','-'],
                                  'Test':[round(r2,4),round(rmse,4),round(mae,4)]})
with pd.ExcelWriter(chemin, engine='openpyxl') as w:
    df_export.to_excel(w, sheet_name='Predictions_30pct', index=True)
    metriques_global.to_excel(w, sheet_name='Metriques', index=False)
    pd.DataFrame(rows_s).to_excel(w, sheet_name='Par_Saison', index=False)
print(f"\n[OK] Fichier sauvegarde : {chemin}")
print("="*75)
