# =============================================================================
# XGBoost SANS FILTRAGE — 5 VARIABLES : pH + TE + SC + TUR + DO (bruts)
# Source : SIDI KHELIFA DATA-2018-2019.xlsx  (données originales non filtrées)
# Split  : 70% Train / 30% Test  (stratifié par saison)
# =============================================================================
import pandas as pd, numpy as np, os, warnings
warnings.filterwarnings('ignore')
from sklearn.model_selection import train_test_split, KFold, cross_val_score
from sklearn.metrics import r2_score, mean_squared_error, mean_absolute_error
import xgboost as xgb

FICHIER       = "SIDI KHELIFA DATA-2018-2019.xlsx"
VARS_MODELE   = ['pH', 'TE', 'SC', 'TUR', 'DO']
VARIABLE_CIBLE= 'AL2SO4'
GRAINE        = 42
SAISONS_ORDRE = ['Hiver', 'Printemps', 'Ete', 'Automne']
DOSSIER       = "resultats_modele"
os.makedirs(DOSSIER, exist_ok=True)

print("="*65)
print(" XGBoost BRUT (sans filtrage) — 5 VARS : pH+TE+SC+TUR+DO")
print("="*65)

# ── Chargement ──────────────────────────────────────────────────
df = pd.read_excel(FICHIER, engine='openpyxl')
df['Date'] = pd.to_datetime({'day': df['DD'], 'month': df['MM'], 'year': df['YY']}, errors='coerce')
for col in VARS_MODELE + [VARIABLE_CIBLE]:
    df[col] = pd.to_numeric(df[col], errors='coerce')
df[VARS_MODELE + [VARIABLE_CIBLE]] = df[VARS_MODELE + [VARIABLE_CIBLE]].interpolate(
    method='linear', limit_direction='both')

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

# ── Lag features ────────────────────────────────────────────────
for v in VARS_MODELE:
    for l in [1,2,3]:
        df[f'{v}_lag{l}'] = df[v].shift(l)

lag_cols = [f'{v}_lag{l}' for v in VARS_MODELE for l in [1,2,3]]
FEATURES  = VARS_MODELE + lag_cols + ['mois_sin','mois_cos','jour_annee']
needed    = VARS_MODELE + [VARIABLE_CIBLE] + lag_cols + ['mois','jour_annee','saison','mois_sin','mois_cos']
df.dropna(subset=needed, inplace=True)
df.reset_index(drop=True, inplace=True)
print(f"\n  Echantillons : {len(df)}  |  Features : {len(FEATURES)}")
print(f"  Variables    : {VARS_MODELE}  [SANS filtrage ondelettes]")

# ── Split 70/30 ──────────────────────────────────────────────────
X, y, saisons = df[FEATURES].values, df[VARIABLE_CIBLE].values, df['saison'].values
X_train, X_test, y_train, y_test, s_train, s_test = train_test_split(
    X, y, saisons, test_size=0.30, random_state=GRAINE, stratify=saisons)
print(f"  Train : {len(X_train)}  |  Test : {len(X_test)}")

# ── Entraînement ─────────────────────────────────────────────────
PARAMS = dict(n_estimators=1000, max_depth=5, learning_rate=0.05,
              subsample=0.8, colsample_bytree=0.8, reg_alpha=0.1,
              reg_lambda=1.0, min_child_weight=3, gamma=0.1,
              random_state=GRAINE, n_jobs=-1)
X_tr, X_val, y_tr, y_val = train_test_split(X_train, y_train, test_size=0.15, random_state=GRAINE)
modele = xgb.XGBRegressor(**PARAMS, early_stopping_rounds=50)
modele.fit(X_tr, y_tr, eval_set=[(X_tr,y_tr),(X_val,y_val)], verbose=False)
print(f"  Meilleure iteration : {modele.best_iteration+1}")

# ── Métriques ────────────────────────────────────────────────────
def metriques(yt, yp):
    return r2_score(yt,yp), float(np.sqrt(mean_squared_error(yt,yp))), float(mean_absolute_error(yt,yp))

y_pred_tr = modele.predict(X_train)
y_pred_te = modele.predict(X_test)
r2_tr,rmse_tr,mae_tr = metriques(y_train, y_pred_tr)
r2_te,rmse_te,mae_te = metriques(y_test,  y_pred_te)

print(f"\n{'Metrique':<10} {'Train':>10} {'Test':>10}")
print("-"*32)
print(f"{'R2':<10} {r2_tr:>10.4f} {r2_te:>10.4f}")
print(f"{'RMSE':<10} {rmse_tr:>10.4f} {rmse_te:>10.4f}")
print(f"{'MAE':<10} {mae_tr:>10.4f} {mae_te:>10.4f}")

params_cv = dict(PARAMS); params_cv['n_estimators'] = modele.best_iteration+1
cv_r2 = cross_val_score(xgb.XGBRegressor(**params_cv), X, y,
                         cv=KFold(5, shuffle=True, random_state=GRAINE), scoring='r2')
print(f"\n  CV 5-Fold R2 : {cv_r2.mean():.4f} +/- {cv_r2.std():.4f}")

print(f"\n  Performances par saison (Test) :")
rows = []
for s in SAISONS_ORDRE:
    idx = s_test == s
    if idx.sum() == 0: continue
    r2s,rmses,maes = metriques(y_test[idx], y_pred_te[idx])
    print(f"    {s:<12} R2={r2s:.4f}  RMSE={rmses:.4f}  MAE={maes:.4f}  n={idx.sum()}")
    rows.append({'Saison':s,'R2':round(r2s,4),'RMSE':round(rmses,4),'MAE':round(maes,4),'N':int(idx.sum())})

imp = pd.Series(modele.feature_importances_, index=FEATURES).sort_values(ascending=False)
print(f"\n  Top 5 features importantes :")
for feat, val in imp.head(5).items():
    print(f"    {feat:<25} {val:.4f}")

# ── Sauvegarde ───────────────────────────────────────────────────
res = pd.DataFrame({'Modele':['5var_tous_brut'],'Variables':[str(VARS_MODELE)],
                    'Filtrage':['Non'],
                    'R2_Train':[round(r2_tr,4)],'RMSE_Train':[round(rmse_tr,4)],'MAE_Train':[round(mae_tr,4)],
                    'R2_Test':[round(r2_te,4)], 'RMSE_Test':[round(rmse_te,4)], 'MAE_Test':[round(mae_te,4)],
                    'CV_R2_moy':[round(cv_r2.mean(),4)],'CV_R2_std':[round(cv_r2.std(),4)]})
chemin = os.path.join(DOSSIER,'xgb_brut_5var_resultats.xlsx')
with pd.ExcelWriter(chemin, engine='openpyxl') as w:
    res.to_excel(w, sheet_name='Global', index=False)
    pd.DataFrame(rows).to_excel(w, sheet_name='Par_Saison', index=False)
    imp.reset_index().rename(columns={'index':'Feature',0:'Importance'}).to_excel(w, sheet_name='Importance', index=False)
print(f"\n[OK] Resultats sauvegardes : {chemin}")
print("="*65)
