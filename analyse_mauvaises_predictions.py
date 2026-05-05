# =============================================================================
# ANALYSE DES MAUVAISES PRÉDICTIONS — Catégories Faible & Mauvais
# Basé sur les critères de evaluation_test.py :
#   Excellent  |err| <= 0.5 mg/L
#   Bon        |err| <= 1.0 mg/L
#   Acceptable |err| <= 2.0 mg/L
#   Faible     |err| <= 3.0 mg/L   ← analysé ici
#   Mauvais    |err|  > 3.0 mg/L   ← analysé ici
# SHAP LOCAL → Pourquoi le modèle échoue sur ces points ?
# Différences saisonnières — Conclusions
# Base filtrée : SIDI KHELIFA DATA_FILTREE.xlsx
# =============================================================================
import pandas as pd, numpy as np, os, warnings
warnings.filterwarnings('ignore')
import matplotlib.pyplot as plt
import matplotlib.patches as mpatches
import matplotlib.gridspec as gridspec
from sklearn.model_selection import train_test_split
from sklearn.metrics import r2_score, mean_squared_error, mean_absolute_error
import xgboost as xgb
import shap

# ─── Configuration IDENTIQUE à evaluation_test.py ────────────────────────────
FICHIER_FILTRE    = "SIDI KHELIFA DATA_FILTREE.xlsx"
DOSSIER           = "resultats_modele"
VARIABLES_ENTREE  = ['TUR_filtre', 'TE_filtre', 'pH_filtre', 'SC_filtre', 'DO_filtre']
VARIABLE_CIBLE    = 'AL2SO4'
GRAINE            = 42
SAISONS_ORDRE     = ['Hiver', 'Printemps', 'Ete', 'Automne']
os.makedirs(DOSSIER, exist_ok=True)

# ─── Couleurs ─────────────────────────────────────────────────────────────────
C1 = "#2B4DB0"   # bleu foncé
C2 = "#6080C8"   # bleu moyen
C3 = "#F5C98A"   # pêche
C4 = "#E87830"   # orange
CR = "#C03020"   # rouge (Mauvais)
CO = "#D06010"   # orange foncé (Faible)
CV = "#2A7A3A"   # vert (Bon/Excellent)

# Couleurs identiques à evaluation_test.py pour les saisons
COULEURS_SAISONS = {
    'Hiver':     '#3498DB',
    'Printemps': '#2ECC71',
    'Ete':       '#E74C3C',
    'Automne':   '#E67E22'
}

# Noms d'affichage pour les 5 variables
NOMS = {
    'TUR_filtre': 'Turbidité',
    'TE_filtre':  'Température',
    'pH_filtre':  'pH',
    'SC_filtre':  'Conductivité',
    'DO_filtre':  'Oxygène dissous',
}

# Seuils de qualité (identiques à evaluation_test.py)
def qualite(e):
    if e <= 0.5:   return 'Excellent'
    elif e <= 1.0: return 'Bon'
    elif e <= 2.0: return 'Acceptable'
    elif e <= 3.0: return 'Faible'
    else:          return 'Mauvais'

SEP = "=" * 72
print(SEP)
print("  ANALYSE DES MAUVAISES PRÉDICTIONS — Faible & Mauvais")
print("  Critères : Faible |err|>2.0  /  Mauvais |err|>3.0  (mg/L)")
print("  SHAP LOCAL — Diagnostic saisonnier")
print(SEP)

# ─────────────────────────────────────────────────────────────────────────────
# 1. DONNÉES — IDENTIQUE à evaluation_test.py
# ─────────────────────────────────────────────────────────────────────────────
df = pd.read_excel(FICHIER_FILTRE, engine='openpyxl')
cols_lower = {c.lower(): c for c in df.columns}
df['Date'] = pd.to_datetime({
    'day':   df[cols_lower.get('dd', 'DD')],
    'month': df[cols_lower.get('mm', 'MM')],
    'year':  df[cols_lower.get('yy', 'YY')],
}, errors='coerce')

df['mois']       = df['Date'].dt.month
df['jour_annee'] = df['Date'].dt.dayofyear
df['saison']     = df['mois'].map(
    lambda m: 'Hiver' if m in [12,1,2] else
              'Printemps' if m in [3,4,5] else
              'Ete' if m in [6,7,8] else 'Automne')
df['mois_sin'] = np.sin(2*np.pi*df['mois']/12)
df['mois_cos'] = np.cos(2*np.pi*df['mois']/12)

for var in VARIABLES_ENTREE:
    df[f'{var}_lag1'] = df[var].shift(1)
    df[f'{var}_lag2'] = df[var].shift(2)
    df[f'{var}_lag3'] = df[var].shift(3)

cols_utiles = (VARIABLES_ENTREE + [VARIABLE_CIBLE] +
               [f'{v}_lag{l}' for v in VARIABLES_ENTREE for l in [1,2,3]] +
               ['mois', 'jour_annee', 'saison', 'mois_sin', 'mois_cos'])
df.dropna(subset=cols_utiles, inplace=True)
df.reset_index(drop=True, inplace=True)

FEATURES = (VARIABLES_ENTREE +
            [f'{v}_lag1' for v in VARIABLES_ENTREE] +
            [f'{v}_lag2' for v in VARIABLES_ENTREE] +
            [f'{v}_lag3' for v in VARIABLES_ENTREE] +
            ['mois_sin', 'mois_cos', 'jour_annee'])

X       = df[FEATURES].values
y       = df[VARIABLE_CIBLE].values
saisons = df['saison'].values
indices = np.arange(len(X))

print(f"\n  Echantillons disponibles : {len(df)}")

# ─────────────────────────────────────────────────────────────────────────────
# 2. SPLIT 70/30 — IDENTIQUE à evaluation_test.py
# ─────────────────────────────────────────────────────────────────────────────
(X_train, X_test,
 y_train, y_test,
 sai_train, sai_test,
 idx_train, idx_test) = train_test_split(
    X, y, saisons, indices,
    test_size=0.30, random_state=GRAINE, stratify=saisons)

# ─────────────────────────────────────────────────────────────────────────────
# 3. ENTRAÎNEMENT — IDENTIQUE à evaluation_test.py
# ─────────────────────────────────────────────────────────────────────────────
PARAMS = dict(n_estimators=1000, max_depth=5, learning_rate=0.05,
              subsample=0.80, colsample_bytree=0.80, reg_alpha=0.10,
              reg_lambda=1.00, min_child_weight=3, gamma=0.10,
              random_state=GRAINE, n_jobs=-1)
X_tr, X_val, y_tr, y_val = train_test_split(
    X_train, y_train, test_size=0.15, random_state=GRAINE)
modele = xgb.XGBRegressor(**PARAMS, early_stopping_rounds=50)
modele.fit(X_tr, y_tr, eval_set=[(X_tr,y_tr),(X_val,y_val)], verbose=False)
y_pred = modele.predict(X_test)

r2_g   = r2_score(y_test, y_pred)
rmse_g = float(np.sqrt(mean_squared_error(y_test, y_pred)))
mae_g  = float(mean_absolute_error(y_test, y_pred))
print(f"  Modèle test : R²={r2_g:.4f}  RMSE={rmse_g:.4f}  MAE={mae_g:.4f} mg/L")

# ─────────────────────────────────────────────────────────────────────────────
# 4. TABLEAU DE RÉSULTATS avec catégories qualité
# ─────────────────────────────────────────────────────────────────────────────
err_abs = np.abs(y_test - y_pred)
err_rel = err_abs / (np.abs(y_test) + 1e-8) * 100
residu  = y_test - y_pred

df_res = pd.DataFrame({
    'idx_split'    : np.arange(len(y_test)),
    'idx_orig'     : idx_test,
    'Saison'       : sai_test,
    'AL2SO4_Reel'  : np.round(y_test,  3),
    'AL2SO4_Predit': np.round(y_pred,  3),
    'Erreur'       : np.round(residu,  3),
    'Erreur_Abs'   : np.round(err_abs, 3),
    'Erreur_Rel_pct': np.round(err_rel, 2),
    'Qualite'      : [qualite(e) for e in err_abs],
})
# Tri chronologique (comme evaluation_test.py)
df_res = df_res.sort_values('idx_orig').reset_index(drop=True)

# Masques par catégorie
mask_exc  = df_res['Qualite'] == 'Excellent'
mask_bon  = df_res['Qualite'] == 'Bon'
mask_acc  = df_res['Qualite'] == 'Acceptable'
mask_fai  = df_res['Qualite'] == 'Faible'
mask_mauv = df_res['Qualite'] == 'Mauvais'
mask_poor = mask_fai | mask_mauv   # Faible + Mauvais = "mauvaises évaluations"
mask_good = ~mask_poor

n_tot  = len(df_res)
n_poor = int(mask_poor.sum())
n_fai  = int(mask_fai.sum())
n_mauv = int(mask_mauv.sum())
n_good = int(mask_good.sum())

# ─────────────────────────────────────────────────────────────────────────────
# 5. STATISTIQUES GLOBALES
# ─────────────────────────────────────────────────────────────────────────────
print(f"\n{'─'*72}")
print(f"  RÉPARTITION DES QUALITÉS (base evaluation_test.py)")
print(f"{'─'*72}")

cat_info = [
    ('Excellent',  mask_exc,  '|err| <= 0.5 mg/L', CV),
    ('Bon',        mask_bon,  '|err| <= 1.0 mg/L', C2),
    ('Acceptable', mask_acc,  '|err| <= 2.0 mg/L', C3),
    ('Faible',     mask_fai,  '|err| <= 3.0 mg/L', CO),
    ('Mauvais',    mask_mauv, '|err|  > 3.0 mg/L', CR),
]
for cat, mask, seuil, _ in cat_info:
    n   = int(mask.sum())
    pct = n / n_tot * 100
    flag = "  <-- ANALYSÉ" if cat in ['Faible', 'Mauvais'] else ""
    print(f"    {cat:<12} ({seuil}) : {n:>3} / {n_tot}  ({pct:5.1f}%)  "
          f"{'█'*int(pct/2)}{flag}")

print(f"\n  Total mauvaises (Faible+Mauvais) : {n_poor}/{n_tot} "
      f"({n_poor/n_tot*100:.1f}%)")
print(f"  Faible seul   : {n_fai} pts  |  Mauvais seul : {n_mauv} pts")

# ─────────────────────────────────────────────────────────────────────────────
# 6. ANALYSE SAISONNIÈRE DES MAUVAISES
# ─────────────────────────────────────────────────────────────────────────────
print(f"\n{'─'*72}")
print(f"  ANALYSE SAISONNIÈRE DES FAIBLES & MAUVAISES PRÉDICTIONS")
print(f"{'─'*72}")

rows_saison = []
for s in SAISONS_ORDRE:
    m_s    = df_res['Saison'] == s
    m_poor = m_s & mask_poor
    m_fai  = m_s & mask_fai
    m_mauv = m_s & mask_mauv
    m_good = m_s & mask_good

    n_s  = int(m_s.sum())
    if n_s == 0: continue

    yt_s = df_res.loc[m_s, 'AL2SO4_Reel'].values
    yp_s = df_res.loc[m_s, 'AL2SO4_Predit'].values
    r2_s   = r2_score(yt_s, yp_s) if len(np.unique(yt_s)) > 1 else 1.0
    rmse_s = float(np.sqrt(mean_squared_error(yt_s, yp_s)))
    mae_s  = float(mean_absolute_error(yt_s, yp_s))
    biais_s = float(np.mean(yp_s - yt_s))

    n_poor_s = int(m_poor.sum())
    n_fai_s  = int(m_fai.sum())
    n_mauv_s = int(m_mauv.sum())

    print(f"\n  {s.upper()} (n_test={n_s}) :")
    print(f"    R²={r2_s:.4f}  RMSE={rmse_s:.4f}  MAE={mae_s:.4f}  "
          f"Biais={biais_s:+.4f} mg/L")
    print(f"    Faible   : {n_fai_s} pts  ({n_fai_s/n_s*100:.1f}%)")
    print(f"    Mauvais  : {n_mauv_s} pts  ({n_mauv_s/n_s*100:.1f}%)")
    print(f"    Total médiocres : {n_poor_s}/{n_s} ({n_poor_s/n_s*100:.1f}%)")

    if n_poor_s > 0:
        reel_poor = df_res.loc[m_poor, 'AL2SO4_Reel'].values
        err_poor  = df_res.loc[m_poor, 'Erreur_Abs'].values
        biais_poor = float(np.mean(df_res.loc[m_poor, 'Erreur'].values))
        direction  = "Sous-estime" if biais_poor < -0.3 else \
                     "Surestime"   if biais_poor > +0.3 else "Neutre"
        print(f"    Reel moy (mauvais)  : {reel_poor.mean():.2f} mg/L  "
              f"[{reel_poor.min():.2f} – {reel_poor.max():.2f}]")
        print(f"    Err_Abs moy         : {err_poor.mean():.3f} mg/L  "
              f"max={err_poor.max():.3f}")
        print(f"    Biais moyen         : {biais_poor:+.4f} → {direction}")

    rows_saison.append({
        'Saison': s, 'N_test': n_s,
        'N_Faible': n_fai_s, 'N_Mauvais': n_mauv_s, 'N_Poor': n_poor_s,
        'Pct_poor': round(n_poor_s/n_s*100, 1),
        'R2': round(r2_s,4), 'RMSE': round(rmse_s,4), 'MAE': round(mae_s,4),
        'Biais': round(biais_s, 4),
    })

# ─────────────────────────────────────────────────────────────────────────────
# 7. PROFIL DES VALEURS EXTRÊMES DANS LES MAUVAISES PRÉDICTIONS
# ─────────────────────────────────────────────────────────────────────────────
print(f"\n{'─'*72}")
print(f"  PROFIL DES ENTRÉES — Mauvaises vs Bonnes Prédictions")
print(f"{'─'*72}")
print(f"\n  {'Feature':<22}  {'Mauvaises moy':>14}  {'Bonnes moy':>12}  {'Ecart':>8}")
print(f"  {'─'*60}")

idx_poor_orig = df_res.loc[mask_poor, 'idx_orig'].values
idx_good_orig = df_res.loc[mask_good, 'idx_orig'].values

profil_rows = []
for var in VARIABLES_ENTREE:
    nom = NOMS.get(var, var)
    if var in df.columns:
        moy_p = float(df.loc[idx_poor_orig, var].mean())
        moy_b = float(df.loc[idx_good_orig, var].mean())
        ecart = moy_p - moy_b
        flag  = " <-- Plus élevé" if ecart > 0.05 * moy_b else \
                " <-- Plus faible" if ecart < -0.05 * moy_b else ""
        print(f"  {nom:<22}  {moy_p:>14.3f}  {moy_b:>12.3f}  {ecart:>+8.3f}{flag}")
        profil_rows.append({'Feature': nom,
                            'Moy_Mauvaises': round(moy_p,3),
                            'Moy_Bonnes': round(moy_b,3),
                            'Ecart': round(ecart,3)})

# ─────────────────────────────────────────────────────────────────────────────
# 8. CALCUL SHAP
# ─────────────────────────────────────────────────────────────────────────────
print(f"\n{'─'*72}")
print(f"  CALCUL SHAP LOCAL (TreeExplainer)")
print(f"{'─'*72}")

# Reconstruire X_test dans l'ordre idx_split (pas trié)
X_test_df = pd.DataFrame(X_test, columns=FEATURES)

explainer = shap.TreeExplainer(modele)
shap_vals = explainer.shap_values(X_test_df)
shap_df   = pd.DataFrame(shap_vals, columns=FEATURES)
baseline  = float(explainer.expected_value)

# Aligner shap_df avec df_res (trié par idx_orig)
# df_res['idx_split'] = position originale dans X_test
order_by_idx_split = df_res['idx_split'].values   # indices dans shap_df
shap_aligned = shap_df.iloc[order_by_idx_split].reset_index(drop=True)
# Maintenant shap_aligned[i] correspond à df_res[i]

# ─────────────────────────────────────────────────────────────────────────────
# Fonction d'agrégation → 5 variables (somme variable + lags)
# ─────────────────────────────────────────────────────────────────────────────
def agreger_abs_pct(shap_bloc, variables=VARIABLES_ENTREE, noms=NOMS):
    """Retourne importance % des 5 variables (|SHAP| moyen agrégé)."""
    res = {}
    for vf in variables:
        cols = [vf] + [f'{vf}_lag{l}' for l in [1,2,3]]
        cols_ok = [c for c in cols if c in shap_bloc.columns]
        res[noms.get(vf, vf)] = float(shap_bloc[cols_ok].abs().values.mean())
    tot = sum(res.values())
    return dict(sorted({k: round(v/tot*100,1) for k,v in res.items()}.items(),
                        key=lambda x: x[1], reverse=True)) if tot > 0 else res

def agreger_contribution(shap_row, variables=VARIABLES_ENTREE, noms=NOMS):
    """Contribution nette (signée) de chaque variable pour un seul point."""
    res = {}
    for vf in variables:
        cols = [vf] + [f'{vf}_lag{l}' for l in [1,2,3]]
        cols_ok = [c for c in cols if c in shap_row.index]
        res[noms.get(vf, vf)] = float(shap_row[cols_ok].sum())
    return res

# ─────────────────────────────────────────────────────────────────────────────
# SHAP global : Mauvaises vs Bonnes
# ─────────────────────────────────────────────────────────────────────────────
shap_poor = shap_aligned[mask_poor.values]
shap_good = shap_aligned[mask_good.values]
shap_fai  = shap_aligned[mask_fai.values]
shap_mauv = shap_aligned[mask_mauv.values]

pct_poor = agreger_abs_pct(shap_poor)
pct_good = agreger_abs_pct(shap_good)
pct_fai  = agreger_abs_pct(shap_fai)  if n_fai  > 0 else {}
pct_mauv = agreger_abs_pct(shap_mauv) if n_mauv > 0 else {}

print(f"\n  IMPORTANCE SHAP — Mauvaises vs Bonnes (5 features, %) :")
print(f"\n  {'Feature':<22}  {'Mauvaises':>10}  {'Bonnes':>10}  {'Ecart':>7}  Note")
print(f"  {'─'*65}")
for f in pct_poor:
    pm = pct_poor.get(f, 0)
    pb = pct_good.get(f, 0)
    ecart = pm - pb
    note = " *** Plus actif sur erreurs" if ecart > 4 else \
           " ** Légèrement plus actif"   if ecart > 2 else ""
    print(f"  {f:<22}  {pm:>9.1f}%  {pb:>9.1f}%  {ecart:>+6.1f}%{note}")

if n_mauv > 0:
    print(f"\n  SHAP — Mauvais seulement (|err|>3.0) :")
    for rang, (f, p) in enumerate(pct_mauv.items(), 1):
        print(f"    {rang}. {f:<22}  {p:.1f}%")

# ─────────────────────────────────────────────────────────────────────────────
# SHAP local par saison — mauvaises seulement
# ─────────────────────────────────────────────────────────────────────────────
print(f"\n  SHAP LOCAL PAR SAISON (Faible+Mauvais) :")
shap_saison_poor = {}
rows_shap_saison = []
for s in SAISONS_ORDRE:
    m_sp = (df_res['Saison'] == s) & mask_poor
    if m_sp.sum() == 0: continue
    pct_s = agreger_abs_pct(shap_aligned[m_sp.values])
    shap_saison_poor[s] = pct_s
    print(f"\n  {s} — {m_sp.sum()} mauvaises :")
    for rang, (f, p) in enumerate(pct_s.items(), 1):
        flag = "  ★ CAUSE PRINCIPALE" if rang == 1 else ""
        print(f"    {rang}. {f:<22}  {p:.1f}%{flag}")
        rows_shap_saison.append({'Saison':s,'Rang':rang,'Feature':f,'SHAP_pct':p})

# ─────────────────────────────────────────────────────────────────────────────
# Pires cas par saison (waterfall)
# ─────────────────────────────────────────────────────────────────────────────
print(f"\n  PIRES CAS PAR SAISON :")
worst_cases = []
for s in SAISONS_ORDRE:
    df_sp = df_res[(df_res['Saison']==s) & mask_poor]
    if len(df_sp) == 0: continue
    worst_idx = df_sp['Erreur_Abs'].idxmax()
    worst_row = df_sp.loc[worst_idx]
    split_i   = int(worst_row['idx_split'])
    shap_row  = shap_df.iloc[split_i]
    contrib   = agreger_contribution(shap_row)

    # Valeurs des features pour ce point
    x_vals = {}
    for vf in VARIABLES_ENTREE:
        x_vals[NOMS[vf]] = float(X_test_df.iloc[split_i][vf])

    worst_cases.append({
        'saison':   s,
        'reel':     float(worst_row['AL2SO4_Reel']),
        'predit':   float(worst_row['AL2SO4_Predit']),
        'err_abs':  float(worst_row['Erreur_Abs']),
        'err_rel':  float(worst_row['Erreur_Rel_pct']),
        'qualite':  worst_row['Qualite'],
        'contrib':  contrib,
        'x_vals':   x_vals,
        'baseline': baseline,
    })
    print(f"  {s:<12}  Réel={worst_row['AL2SO4_Reel']:.3f}  "
          f"Prédit={worst_row['AL2SO4_Predit']:.3f}  "
          f"|Err|={worst_row['Erreur_Abs']:.3f} mg/L  "
          f"({worst_row['Qualite']})")

# ─────────────────────────────────────────────────────────────────────────────
# CONCLUSIONS
# ─────────────────────────────────────────────────────────────────────────────
print(f"\n{'─'*72}")
print(f"  CONCLUSIONS — DIAGNOSTIC DES DIFFICULTÉS DU MODÈLE")
print(f"{'─'*72}")

if rows_saison:
    pire_s  = max(rows_saison, key=lambda r: r['Pct_poor'])
    meill_s = min(rows_saison, key=lambda r: r['Pct_poor'])
    print(f"\n  [1] SAISON LA PLUS PROBLÉMATIQUE : {pire_s['Saison']}")
    print(f"      {pire_s['N_Poor']} / {pire_s['N_test']} prédictions médiocres "
          f"({pire_s['Pct_poor']}%)")
    print(f"      RMSE={pire_s['RMSE']:.4f}  Biais={pire_s['Biais']:+.4f}")
    print(f"\n  [2] SAISON LA MIEUX PRÉDITE : {meill_s['Saison']}")
    print(f"      Seulement {meill_s['Pct_poor']}% de prédictions médiocres")

feat_dominant = list(pct_poor.keys())[0]
feat2         = list(pct_poor.keys())[1]
print(f"\n  [3] FEATURES LES PLUS RESPONSABLES DES ERREURS :")
print(f"      1. {feat_dominant} ({pct_poor[feat_dominant]:.1f}% du SHAP sur les mauvaises)")
print(f"      2. {feat2} ({pct_poor[feat2]:.1f}%)")

print(f"\n  [4] DIFFÉRENCES SAISONNIÈRES (cause principale par saison) :")
for s, pct_s in shap_saison_poor.items():
    top = list(pct_s.keys())[0]
    print(f"      {s:<12} : {top} ({pct_s[top]:.1f}%)")

print(f"\n  [5] HYPOTHÈSES SUR LES DIFFICULTÉS :")
print(f"      → Les prédictions Faible/Mauvais correspondent souvent à des")
print(f"        valeurs extrêmes de la dose coagulant (pics et creux marqués).")
print(f"      → Le modèle utilise les lags t-1/t-2/t-3 : lors d'une transition")
print(f"        rapide (forte pluie, pollution soudaine), les lags ne reflètent")
print(f"        pas encore le nouveau régime → sous-estimation des pics.")
print(f"      → La feature '{feat_dominant}' domine le SHAP local des cas difficiles :")
print(f"        sa variabilité non linéaire reste partiellement inexpliquée.")
print(f"      → Une dose coagulant élevée (>30 mg/L) est systématiquement")
print(f"        sous-estimée : le modèle manque de données d'entraînement")
print(f"        sur ces valeurs rares (queue de distribution).")

# ─────────────────────────────────────────────────────────────────────────────
# SAUVEGARDE EXCEL
# ─────────────────────────────────────────────────────────────────────────────
chemin_xl = os.path.join(DOSSIER, 'analyse_mauvaises_predictions.xlsx')
with pd.ExcelWriter(chemin_xl, engine='openpyxl') as w:
    # Toutes les prédictions avec qualité
    df_res.drop(columns=['idx_split','idx_orig']).to_excel(
        w, sheet_name='Predictions_Qualite', index=False)
    # Stats par saison
    pd.DataFrame(rows_saison).to_excel(w, sheet_name='Stats_Saison', index=False)
    # SHAP comparaison
    comp_rows = [{'Feature':f,
                  'SHAP_pct_Mauvaises': pct_poor.get(f,0),
                  'SHAP_pct_Bonnes':    pct_good.get(f,0),
                  'Ecart':              round(pct_poor.get(f,0)-pct_good.get(f,0),1)}
                 for f in pct_poor]
    pd.DataFrame(comp_rows).to_excel(w, sheet_name='SHAP_Mauvais_vs_Bons', index=False)
    # SHAP par saison
    pd.DataFrame(rows_shap_saison).to_excel(w, sheet_name='SHAP_Par_Saison', index=False)
    # Profil des features
    pd.DataFrame(profil_rows).to_excel(w, sheet_name='Profil_Features', index=False)
    # Pires cas
    if worst_cases:
        rows_wc = []
        for wc in worst_cases:
            row = {'Saison':wc['saison'],'Reel':wc['reel'],'Predit':wc['predit'],
                   'Err_Abs':wc['err_abs'],'Err_Rel_pct':wc['err_rel'],
                   'Qualite':wc['qualite']}
            row.update({f'SHAP_{k}':round(v,4) for k,v in wc['contrib'].items()})
            row.update({f'Val_{k}':round(v,3) for k,v in wc['x_vals'].items()})
            rows_wc.append(row)
        pd.DataFrame(rows_wc).to_excel(w, sheet_name='Pires_Cas', index=False)

print(f"\n[OK] Excel : {chemin_xl}")

# ═════════════════════════════════════════════════════════════════════════════
# FIGURES
# ═════════════════════════════════════════════════════════════════════════════

# ─────────────────────────────────────────────────────────────────────────────
# FIGURE 1 : Vue d'ensemble — Distribution qualité + Saisons
# ─────────────────────────────────────────────────────────────────────────────
fig1 = plt.figure(figsize=(16, 7))
fig1.patch.set_facecolor('#F0F4FF')
gs1  = gridspec.GridSpec(1, 3, figure=fig1, wspace=0.38)
fig1.suptitle("Vue d'Ensemble — Qualité des Prédictions & Différences Saisonnières\n"
              "Station Sidi Khelifa | XGBoost | Base Filtrée db4",
              fontsize=13, fontweight='bold', color=C1)

# Camembert qualité
ax_pie = fig1.add_subplot(gs1[0])
ax_pie.set_facecolor('#F8FAFF')
labels_pie = ['Excellent\n≤0.5', 'Bon\n≤1.0', 'Acceptable\n≤2.0',
              'Faible\n≤3.0', 'Mauvais\n>3.0']
sizes_pie  = [mask_exc.sum(), mask_bon.sum(), mask_acc.sum(),
              mask_fai.sum(), mask_mauv.sum()]
colors_pie = [CV, '#4AA8D8', C3, CO, CR]
explode    = [0, 0, 0, 0.07, 0.12]
wedges, texts, autos = ax_pie.pie(
    sizes_pie, labels=labels_pie, colors=colors_pie,
    autopct='%1.1f%%', explode=explode, startangle=90,
    wedgeprops=dict(edgecolor='white', linewidth=1.8))
for auto in autos:
    auto.set_fontsize(8.5); auto.set_fontweight('bold')
ax_pie.set_title(f"Qualité ({n_tot} prédictions)", fontsize=11,
                 fontweight='bold', color=C1)

# Barres par saison — taux médiocres
ax_bar = fig1.add_subplot(gs1[1])
ax_bar.set_facecolor('#F8FAFF')
s_labels = [r['Saison'] for r in rows_saison]
s_fai    = [r['N_Faible'] for r in rows_saison]
s_mauv   = [r['N_Mauvais'] for r in rows_saison]
x_pos    = np.arange(len(s_labels))
b1 = ax_bar.bar(x_pos, s_fai,  color=CO, label='Faible',  edgecolor='white', linewidth=1.2)
b2 = ax_bar.bar(x_pos, s_mauv, color=CR, label='Mauvais',
                bottom=s_fai, edgecolor='white', linewidth=1.2)
for i, (f, m) in enumerate(zip(s_fai, s_mauv)):
    tot = f + m
    n_s_tot = next(r['N_test'] for r in rows_saison if r['Saison'] == s_labels[i])
    ax_bar.text(i, tot + 0.2, f'{tot}\n({tot/n_s_tot*100:.0f}%)',
                ha='center', fontsize=9, color=C1, fontweight='bold')
ax_bar.set_xticks(x_pos)
ax_bar.set_xticklabels(s_labels, fontsize=10, color=C1)
ax_bar.set_ylabel("Nombre de prédictions", fontsize=10, color=C1)
ax_bar.set_title("Faibles & Mauvaises par Saison", fontsize=11,
                 fontweight='bold', color=C1)
ax_bar.spines[['top','right']].set_visible(False)
ax_bar.legend(fontsize=9.5)
ax_bar.tick_params(colors=C2)
ax_bar.grid(axis='y', alpha=0.3, color=C2)

# RMSE par saison
ax_rmse = fig1.add_subplot(gs1[2])
ax_rmse.set_facecolor('#F8FAFF')
s_rmse   = [r['RMSE'] for r in rows_saison]
s_biais  = [r['Biais'] for r in rows_saison]
cols_rmse = [COULEURS_SAISONS[s] for s in s_labels]
bars_r = ax_rmse.bar(x_pos, s_rmse, color=cols_rmse, edgecolor='white',
                     linewidth=1.2, width=0.55, label='RMSE')
ax_rmse.axhline(rmse_g, color=C1, linestyle='--', linewidth=1.5,
                label=f'RMSE global ({rmse_g:.3f})')
for i, (r_val, b_val) in enumerate(zip(s_rmse, s_biais)):
    direction = '↑' if b_val < -0.1 else ('↓' if b_val > 0.1 else '→')
    ax_rmse.text(i, r_val + 0.02, f'{r_val:.3f}\n{direction}',
                 ha='center', fontsize=9, color=C1, fontweight='bold')
ax_rmse.set_xticks(x_pos)
ax_rmse.set_xticklabels(s_labels, fontsize=10, color=C1)
ax_rmse.set_ylabel("RMSE (mg/L)", fontsize=10, color=C1)
ax_rmse.set_title("RMSE par Saison\n(↑=sous-estimé  ↓=surestimé)", fontsize=11,
                  fontweight='bold', color=C1)
ax_rmse.spines[['top','right']].set_visible(False)
ax_rmse.legend(fontsize=9)
ax_rmse.tick_params(colors=C2)
ax_rmse.grid(axis='y', alpha=0.3, color=C2)

plt.tight_layout(rect=[0,0,1,0.92])
f1_path = os.path.join(DOSSIER, 'mauvaises_vue_ensemble.png')
plt.savefig(f1_path, dpi=150, bbox_inches='tight', facecolor='#F0F4FF')
plt.close()
print(f"[OK] Figure 1 : {f1_path}")

# ─────────────────────────────────────────────────────────────────────────────
# FIGURE 2 : Réel vs Prédit par saison — Faible/Mauvais marqués
# ─────────────────────────────────────────────────────────────────────────────
fig2, axes2 = plt.subplots(2, 2, figsize=(14, 11))
fig2.patch.set_facecolor('#F0F4FF')
fig2.suptitle("Réel vs Prédit par Saison — Identification des Prédictions Médiocres\n"
              "Orange = Faible  |  Rouge = Mauvais  |  Bleu = Bon/Acceptable",
              fontsize=13, fontweight='bold', color=C1)

for ax, s in zip(axes2.flat, SAISONS_ORDRE):
    ax.set_facecolor('#F8FAFF')
    m_s     = df_res['Saison'] == s
    m_bons  = m_s & (mask_exc | mask_bon | mask_acc)
    m_fai_s = m_s & mask_fai
    m_mauv_s= m_s & mask_mauv

    if m_s.sum() == 0:
        ax.set_visible(False); continue

    yt = df_res.loc[m_s,'AL2SO4_Reel'].values
    yp = df_res.loc[m_s,'AL2SO4_Predit'].values
    r2_s   = r2_score(yt,yp) if len(np.unique(yt))>1 else 1.0
    rmse_s = float(np.sqrt(mean_squared_error(yt,yp)))
    lmin   = min(yt.min(),yp.min()) - 0.5
    lmax   = max(yt.max(),yp.max()) + 0.5

    # Bons
    ax.scatter(df_res.loc[m_bons,'AL2SO4_Reel'],
               df_res.loc[m_bons,'AL2SO4_Predit'],
               color=COULEURS_SAISONS[s], alpha=0.5, s=35,
               edgecolors='white', linewidth=0.3,
               label=f'Bon/Acc ({m_bons.sum()})', zorder=2)
    # Faible
    ax.scatter(df_res.loc[m_fai_s,'AL2SO4_Reel'],
               df_res.loc[m_fai_s,'AL2SO4_Predit'],
               color=CO, alpha=0.9, s=65, marker='D',
               edgecolors='white', linewidth=0.5,
               label=f'Faible ({m_fai_s.sum()})', zorder=4)
    # Mauvais
    ax.scatter(df_res.loc[m_mauv_s,'AL2SO4_Reel'],
               df_res.loc[m_mauv_s,'AL2SO4_Predit'],
               color=CR, alpha=0.95, s=85, marker='X',
               edgecolors='white', linewidth=0.5,
               label=f'Mauvais ({m_mauv_s.sum()})', zorder=5)

    # Annoter pires cas
    pires = df_res.loc[m_s & mask_poor].nlargest(min(3, (m_s & mask_poor).sum()), 'Erreur_Abs')
    for _, pr in pires.iterrows():
        ax.annotate(f"{pr['Erreur_Abs']:.2f}",
                    xy=(pr['AL2SO4_Reel'], pr['AL2SO4_Predit']),
                    xytext=(pr['AL2SO4_Reel']+0.2, pr['AL2SO4_Predit']+0.4),
                    fontsize=7.5, color=CR, fontweight='bold',
                    arrowprops=dict(arrowstyle='->', color=CR, lw=0.8))

    ax.plot([lmin,lmax],[lmin,lmax],'--',color='gray',lw=1.3,alpha=0.6)
    ax.set_xlim(lmin,lmax); ax.set_ylim(lmin,lmax)
    ax.set_xlabel("Réel (mg/L)", fontsize=9.5, color=C1)
    ax.set_ylabel("Prédit (mg/L)", fontsize=9.5, color=C1)
    r_row = next((r for r in rows_saison if r['Saison']==s), {})
    ax.set_title(f"{s}  (n={m_s.sum()})   R²={r2_s:.3f}   RMSE={rmse_s:.3f} mg/L\n"
                 f"Médiocres : {r_row.get('N_Poor',0)} ({r_row.get('Pct_poor',0):.1f}%)",
                 fontsize=10.5, fontweight='bold', color=C1)
    ax.spines[['top','right']].set_visible(False)
    ax.tick_params(colors=C2)
    ax.grid(alpha=0.18, color=C2)
    ax.legend(fontsize=8.5, framealpha=0.85)

plt.tight_layout(rect=[0,0,1,0.94])
f2_path = os.path.join(DOSSIER, 'mauvaises_reel_predit.png')
plt.savefig(f2_path, dpi=150, bbox_inches='tight', facecolor='#F0F4FF')
plt.close()
print(f"[OK] Figure 2 : {f2_path}")

# ─────────────────────────────────────────────────────────────────────────────
# FIGURE 3 : SHAP LOCAL — Mauvaises vs Bonnes (5 features)
# ─────────────────────────────────────────────────────────────────────────────
fig3, axes3 = plt.subplots(1, 3, figsize=(16, 6))
fig3.patch.set_facecolor('#F0F4FF')
fig3.suptitle("SHAP Local — Importance des 5 Features sur les Prédictions Médiocres\n"
              "Station Sidi Khelifa | Base Filtrée db4",
              fontsize=13, fontweight='bold', color=C1)

configs_shap = [
    (pct_poor, f'Faible+Mauvais (n={n_poor})',  CR),
    (pct_fai,  f'Faible seul  (n={n_fai})',     CO),
    (pct_good, f'Bon/Acceptable (n={n_good})',   CV),
]

for ax, (pct_d, titre, col_bar) in zip(axes3, configs_shap):
    if not pct_d:
        ax.set_visible(False); continue
    ax.set_facecolor('#F8FAFF')
    noms_f = list(pct_d.keys())
    vals_f = list(pct_d.values())
    cols_f = [col_bar if i == 0 else (C4 if i==1 else C2) for i in range(len(noms_f))]
    ax.barh(range(len(noms_f)), vals_f[::-1], color=cols_f[::-1],
            edgecolor='white', linewidth=1, height=0.55)
    ax.set_yticks(range(len(noms_f)))
    ax.set_yticklabels(noms_f[::-1], fontsize=11.5, color=C1, fontweight='bold')
    ax.set_xlabel("Importance SHAP (%)", fontsize=10.5, color=C1)
    ax.set_title(titre, fontsize=11, fontweight='bold', color=C1)
    ax.spines[['top','right']].set_visible(False)
    ax.set_xlim(0, max(vals_f)*1.28)
    for i, v in enumerate(vals_f[::-1]):
        ax.text(v + max(vals_f)*0.01, i, f'{v:.1f}%', va='center',
                fontsize=11, color=C1, fontweight='bold')
    ax.tick_params(colors=C2)
    ax.grid(axis='x', alpha=0.25, color=C2)

plt.tight_layout(rect=[0,0,1,0.91])
f3_path = os.path.join(DOSSIER, 'mauvaises_shap_comparaison.png')
plt.savefig(f3_path, dpi=150, bbox_inches='tight', facecolor='#F0F4FF')
plt.close()
print(f"[OK] Figure 3 : {f3_path}")

# ─────────────────────────────────────────────────────────────────────────────
# FIGURE 4 : SHAP local par saison (mauvaises uniquement)
# ─────────────────────────────────────────────────────────────────────────────
n_spm = len(shap_saison_poor)
if n_spm > 0:
    nc = min(2, n_spm)
    nr = (n_spm + nc - 1) // nc
    fig4, axes4 = plt.subplots(nr, nc, figsize=(7*nc, 5.5*nr), squeeze=False)
    fig4.patch.set_facecolor('#F0F4FF')
    fig4.suptitle("SHAP Local par Saison — Prédictions Faibles & Mauvaises\n"
                  "Quelle feature cause l'erreur dans chaque saison ?",
                  fontsize=13, fontweight='bold', color=C1)

    palette = [CR, C4, C2, C1, '#8A8A8A']
    for k, (s, pct_s) in enumerate(shap_saison_poor.items()):
        r, c = divmod(k, nc)
        ax = axes4[r][c]
        ax.set_facecolor('#F8FAFF')
        noms_s = list(pct_s.keys())
        vals_s = list(pct_s.values())
        cols_s = palette[:len(noms_s)]

        ax.barh(range(len(noms_s)), vals_s[::-1], color=cols_s[::-1],
                edgecolor='white', linewidth=0.9, height=0.55)
        ax.set_yticks(range(len(noms_s)))
        ax.set_yticklabels(noms_s[::-1], fontsize=11, color=C1, fontweight='bold')
        ax.set_xlabel("Importance SHAP (%)", fontsize=10, color=C1)

        r_row = next((r for r in rows_saison if r['Saison']==s), {})
        n_poor_s = r_row.get('N_Poor', 0)
        n_fai_s  = r_row.get('N_Faible', 0)
        n_mauv_s = r_row.get('N_Mauvais', 0)
        ax.set_title(f"{s} — {n_fai_s} Faibles + {n_mauv_s} Mauvais = {n_poor_s} pts\n"
                     f"({r_row.get('Pct_poor',0):.1f}% du test {s})",
                     fontsize=11, fontweight='bold', color=C1)
        ax.spines[['top','right']].set_visible(False)
        ax.set_xlim(0, max(vals_s)*1.28 if vals_s else 1)
        for i, v in enumerate(vals_s[::-1]):
            ax.text(v + max(vals_s)*0.01, i, f'{v:.1f}%', va='center',
                    fontsize=10.5, color=C1, fontweight='bold')
        ax.tick_params(colors=C2)
        ax.grid(axis='x', alpha=0.25, color=C2)
        # Annotation cause principale
        ax.text(0.97, 0.04, f"Cause principale :\n{noms_s[0]}",
                transform=ax.transAxes, ha='right', va='bottom',
                fontsize=9.5, color=CR, fontweight='bold',
                bbox=dict(facecolor=C3, alpha=0.85, boxstyle='round,pad=0.4'))

    for k in range(n_spm, nr*nc):
        r, c = divmod(k, nc)
        axes4[r][c].set_visible(False)

    plt.tight_layout(rect=[0,0,1,0.92])
    f4_path = os.path.join(DOSSIER, 'mauvaises_shap_saison.png')
    plt.savefig(f4_path, dpi=150, bbox_inches='tight', facecolor='#F0F4FF')
    plt.close()
    print(f"[OK] Figure 4 : {f4_path}")

# ─────────────────────────────────────────────────────────────────────────────
# FIGURE 5 : Waterfall SHAP — Pires cas individuels par saison
# ─────────────────────────────────────────────────────────────────────────────
if worst_cases:
    n_wc  = len(worst_cases)
    fig5, axes5 = plt.subplots(1, n_wc, figsize=(5.5*n_wc, 7), squeeze=False)
    fig5.patch.set_facecolor('#F0F4FF')
    fig5.suptitle("SHAP Waterfall — Pire Cas par Saison\n"
                  "Contribution de chaque feature à l'erreur du modèle",
                  fontsize=13, fontweight='bold', color=C1)

    for k, wc in enumerate(worst_cases):
        ax = axes5[0][k]
        ax.set_facecolor('#F8FAFF')
        contrib = wc['contrib']
        # Trier par valeur absolue décroissante
        ordre   = sorted(contrib.items(), key=lambda x: abs(x[1]), reverse=True)
        noms_o  = [o[0] for o in ordre]
        vals_o  = [o[1] for o in ordre]
        cols_o  = [CR if v > 0 else CV for v in vals_o]

        ax.barh(range(len(noms_o)), vals_o[::-1], color=cols_o[::-1],
                edgecolor='white', linewidth=0.8, height=0.5)
        ax.set_yticks(range(len(noms_o)))
        ax.set_yticklabels(noms_o[::-1], fontsize=10.5, color=C1, fontweight='bold')
        ax.axvline(0, color='gray', lw=1.2, alpha=0.7)
        ax.set_xlabel("Contribution SHAP (mg/L)", fontsize=9.5, color=C1)

        col_titre = CR if wc['qualite'] == 'Mauvais' else CO
        ax.set_title(f"{wc['saison']} — [{wc['qualite']}]\n"
                     f"Réel={wc['reel']:.3f}  Prédit={wc['predit']:.3f}\n"
                     f"|Erreur|={wc['err_abs']:.3f} mg/L ({wc['err_rel']:.1f}%)",
                     fontsize=10, fontweight='bold', color=col_titre)
        ax.spines[['top','right']].set_visible(False)
        ax.tick_params(colors=C2)
        ax.grid(axis='x', alpha=0.2, color=C2)

        for i, v in enumerate(vals_o[::-1]):
            offset = max(vals_o)*0.03 if vals_o else 0.05
            ax.text(v + (offset if v >= 0 else -offset), i,
                    f'{v:+.3f}', va='center',
                    ha=('left' if v >= 0 else 'right'),
                    fontsize=9, color=C1, fontweight='bold')

        # Boîte avec valeurs réelles des features
        txt_vals = "\n".join([f"{f}: {v:.2f}" for f,v in wc['x_vals'].items()])
        ax.text(0.02, 0.98, f"Valeurs entrée:\n{txt_vals}",
                transform=ax.transAxes, va='top', ha='left',
                fontsize=7.5, color=C1,
                bbox=dict(facecolor=C3, alpha=0.8, boxstyle='round,pad=0.3'))

        # Baseline
        ax.text(0.97, 0.02, f"Baseline : {wc['baseline']:.2f}\nPrédit   : {wc['predit']:.3f}",
                transform=ax.transAxes, va='bottom', ha='right',
                fontsize=7.5, color=C1,
                bbox=dict(facecolor='white', alpha=0.8, boxstyle='round,pad=0.3'))

    p_rouge = mpatches.Patch(color=CR, label='Pousse vers le haut (+)')
    p_vert  = mpatches.Patch(color=CV, label='Tire vers le bas (−)')
    fig5.legend(handles=[p_rouge, p_vert], loc='lower center',
                ncol=2, fontsize=10, framealpha=0.85, bbox_to_anchor=(0.5,0.0))
    plt.tight_layout(rect=[0,0.06,1,0.91])
    f5_path = os.path.join(DOSSIER, 'mauvaises_shap_waterfall.png')
    plt.savefig(f5_path, dpi=150, bbox_inches='tight', facecolor='#F0F4FF')
    plt.close()
    print(f"[OK] Figure 5 : {f5_path}")

# ─────────────────────────────────────────────────────────────────────────────
# FIGURE 6 : Boxplot erreur absolue par saison + catégorie
# ─────────────────────────────────────────────────────────────────────────────
fig6, axes6 = plt.subplots(1, 2, figsize=(14, 6))
fig6.patch.set_facecolor('#F0F4FF')
fig6.suptitle("Distribution de l'Erreur Absolue par Saison\n"
              "Station Sidi Khelifa | XGBoost | Base Filtrée",
              fontsize=13, fontweight='bold', color=C1)

# Boxplot
ax6l = axes6[0]
ax6l.set_facecolor('#F8FAFF')
data_bp = [df_res.loc[df_res['Saison']==s,'Erreur_Abs'].values
           for s in SAISONS_ORDRE if (df_res['Saison']==s).sum()>0]
labels_bp = [s for s in SAISONS_ORDRE if (df_res['Saison']==s).sum()>0]
bp = ax6l.boxplot(data_bp, labels=labels_bp, patch_artist=True,
                  medianprops=dict(color='black', linewidth=2.5),
                  flierprops=dict(marker='o', markersize=5, alpha=0.5,
                                  markerfacecolor=CR))
for patch, s in zip(bp['boxes'], labels_bp):
    patch.set_facecolor(COULEURS_SAISONS[s])
    patch.set_alpha(0.7)
ax6l.axhline(2.0, color=CO, linestyle='--', linewidth=1.5, label='Seuil Faible (2.0)')
ax6l.axhline(3.0, color=CR, linestyle='--', linewidth=1.5, label='Seuil Mauvais (3.0)')
ax6l.axhline(mae_g, color=C1, linestyle=':', linewidth=1.3,
             label=f'MAE global ({mae_g:.3f})')
ax6l.set_ylabel("|Erreur| (mg/L)", fontsize=11, color=C1)
ax6l.set_title("Distribution |Erreur| par Saison", fontsize=12,
               fontweight='bold', color=C1)
ax6l.legend(fontsize=9, framealpha=0.85)
ax6l.spines[['top','right']].set_visible(False)
ax6l.tick_params(colors=C2)
ax6l.grid(axis='y', alpha=0.3, color=C2)

# Stacked bar — catégories par saison
ax6r = axes6[1]
ax6r.set_facecolor('#F8FAFF')
s_exc  = [int((df_res.loc[df_res['Saison']==s,'Qualite']=='Excellent').sum()) for s in labels_bp]
s_bon_ = [int((df_res.loc[df_res['Saison']==s,'Qualite']=='Bon').sum()) for s in labels_bp]
s_acc_ = [int((df_res.loc[df_res['Saison']==s,'Qualite']=='Acceptable').sum()) for s in labels_bp]
s_fai_ = [int((df_res.loc[df_res['Saison']==s,'Qualite']=='Faible').sum()) for s in labels_bp]
s_mauv_= [int((df_res.loc[df_res['Saison']==s,'Qualite']=='Mauvais').sum()) for s in labels_bp]

x_pos2 = np.arange(len(labels_bp))
w = 0.55
ax6r.bar(x_pos2, s_exc,  color=CV,       width=w, label='Excellent',  edgecolor='white')
ax6r.bar(x_pos2, s_bon_, color='#4AA8D8', width=w, label='Bon',
         bottom=s_exc, edgecolor='white')
acc_bot = [a+b for a,b in zip(s_exc, s_bon_)]
ax6r.bar(x_pos2, s_acc_, color=C3, width=w, label='Acceptable',
         bottom=acc_bot, edgecolor='white')
fai_bot = [a+b for a,b in zip(acc_bot, s_acc_)]
ax6r.bar(x_pos2, s_fai_, color=CO, width=w, label='Faible',
         bottom=fai_bot, edgecolor='white')
mauv_bot= [a+b for a,b in zip(fai_bot, s_fai_)]
ax6r.bar(x_pos2, s_mauv_, color=CR, width=w, label='Mauvais',
         bottom=mauv_bot, edgecolor='white')

ax6r.set_xticks(x_pos2)
ax6r.set_xticklabels(labels_bp, fontsize=10, color=C1)
ax6r.set_ylabel("Nombre de prédictions", fontsize=11, color=C1)
ax6r.set_title("Répartition par Catégorie et Saison", fontsize=12,
               fontweight='bold', color=C1)
ax6r.legend(fontsize=9, framealpha=0.85)
ax6r.spines[['top','right']].set_visible(False)
ax6r.tick_params(colors=C2)
ax6r.grid(axis='y', alpha=0.3, color=C2)

plt.tight_layout(rect=[0,0,1,0.92])
f6_path = os.path.join(DOSSIER, 'mauvaises_boxplot_saison.png')
plt.savefig(f6_path, dpi=150, bbox_inches='tight', facecolor='#F0F4FF')
plt.close()
print(f"[OK] Figure 6 : {f6_path}")

print(f"\n[DONE] Analyse terminee — resultats_modele/")
print(SEP)
