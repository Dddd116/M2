# =============================================================================
# CLASSEMENT DES FEATURES — SHAP (SHapley Additive exPlanations)
# 5 variables — Importance en % — pas de détail des lags
# Base filtrée : SIDI KHELIFA DATA_FILTREE.xlsx
# Couleurs : #2B4DB0 | #6080C8 | #F5C98A | #E87830
# =============================================================================
import pandas as pd, numpy as np, os, warnings
warnings.filterwarnings('ignore')
import matplotlib.pyplot as plt
import matplotlib.patches as mpatches
from sklearn.model_selection import train_test_split
from sklearn.metrics import r2_score, mean_squared_error, mean_absolute_error
import xgboost as xgb
import shap

FICHIER  = "SIDI KHELIFA DATA_FILTREE.xlsx"
CIBLE    = 'AL2SO4'
GRAINE   = 42
DOSSIER  = "resultats_modele"
os.makedirs(DOSSIER, exist_ok=True)

C1 = "#2B4DB0"; C2 = "#6080C8"; C3 = "#F5C98A"; C4 = "#E87830"
SAISONS_ORDRE = ['Hiver', 'Printemps', 'Ete', 'Automne']

NOMS_AFFICHAGE = {
    'TUR_filtre': 'Turbidité',
    'TE_filtre' : 'Température',
    'pH_filtre' : 'pH',
    'SC_filtre' : 'Conductivité',
    'DO_filtre' : 'Oxygène dissous',
}

print("="*60)
print(" CLASSEMENT FEATURES — SHAP")
print(" 5 variables — Importance en %")
print("="*60)

# ── Chargement ────────────────────────────────────────────────────────────────
df = pd.read_excel(FICHIER, engine='openpyxl')
df.columns = [c.strip() for c in df.columns]
dd = next(c for c in df.columns if c.lower() == 'dd')
mm = next(c for c in df.columns if c.lower() == 'mm')
yy = next(c for c in df.columns if c.lower() == 'yy')
df['Date'] = pd.to_datetime({'day':df[dd],'month':df[mm],'year':df[yy]}, errors='coerce')

VARS_F = [c for c in ['TUR_filtre','TE_filtre','pH_filtre','SC_filtre','DO_filtre'] if c in df.columns]
if not VARS_F:
    VARS_F = [c for c in ['TUR','TE','pH','SC','DO'] if c in df.columns]
    NOMS_AFFICHAGE = {'TUR':'Turbidité','TE':'Température','pH':'pH',
                      'SC':'Conductivité','DO':'Oxygène dissous'}

for c in VARS_F + [CIBLE]:
    df[c] = pd.to_numeric(df[c], errors='coerce')
df[VARS_F + [CIBLE]] = df[VARS_F + [CIBLE]].interpolate(method='linear', limit_direction='both')
df['mois']       = df['Date'].dt.month
df['jour_annee'] = df['Date'].dt.dayofyear
df['saison'] = df['mois'].map(
    lambda m: 'Hiver' if m in [12,1,2] else
              'Printemps' if m in [3,4,5] else
              'Ete' if m in [6,7,8] else 'Automne')
df['mois_sin'] = np.sin(2*np.pi*df['mois']/12)
df['mois_cos'] = np.cos(2*np.pi*df['mois']/12)

for v in VARS_F:
    for l in [1,2,3]:
        df[f'{v}_lag{l}'] = df[v].shift(l)

lag_cols = [f'{v}_lag{l}' for v in VARS_F for l in [1,2,3]]
FEATURES = VARS_F + lag_cols + ['mois_sin','mois_cos','jour_annee']
needed   = VARS_F + [CIBLE] + lag_cols + ['mois','jour_annee','mois_sin','mois_cos']
df.dropna(subset=needed, inplace=True)
df.reset_index(drop=True, inplace=True)
print(f"\n  Echantillons : {len(df)}  |  Features totales : {len(FEATURES)}")

X, y = df[FEATURES].values, df[CIBLE].values
saisons = df['saison'].values
X_train, X_test, y_train, y_test, s_train, s_test = train_test_split(
    X, y, saisons, test_size=0.30, random_state=GRAINE, stratify=saisons)
X_tr, X_val, y_tr, y_val = train_test_split(X_train, y_train, test_size=0.15, random_state=GRAINE)

PARAMS = dict(n_estimators=1000, max_depth=5, learning_rate=0.05,
              subsample=0.8, colsample_bytree=0.8, reg_alpha=0.1,
              reg_lambda=1.0, min_child_weight=3, gamma=0.1,
              random_state=GRAINE, n_jobs=-1)
modele = xgb.XGBRegressor(**PARAMS, early_stopping_rounds=50)
modele.fit(X_tr, y_tr, eval_set=[(X_tr,y_tr),(X_val,y_val)], verbose=False)

y_pred = modele.predict(X_test)
r2   = r2_score(y_test, y_pred)
rmse = float(np.sqrt(mean_squared_error(y_test, y_pred)))
mae  = float(mean_absolute_error(y_test, y_pred))
print(f"  Modele : R²={r2:.4f}   RMSE={rmse:.4f} mg/L   MAE={mae:.4f} mg/L")

# ── Calcul SHAP ───────────────────────────────────────────────────────────────
print("\n  Calcul valeurs SHAP (TreeExplainer)...")
X_test_df  = pd.DataFrame(X_test, columns=FEATURES)
explainer  = shap.TreeExplainer(modele)
shap_vals  = explainer.shap_values(X_test_df)
shap_df    = pd.DataFrame(np.abs(shap_vals), columns=FEATURES)

# ── Agrégation par variable de base (somme |SHAP| : variable + lags) ─────────
def agreger_shap(shap_df_loc, vars_f, noms):
    res = {}
    for vf in vars_f:
        nom = noms.get(vf, vf)
        cols_vf = [vf] + [f'{vf}_lag{l}' for l in [1,2,3]]
        cols_ok = [c for c in cols_vf if c in shap_df_loc.columns]
        res[nom] = float(shap_df_loc[cols_ok].values.mean())
    tot = sum(res.values())
    return dict(sorted({k: round(v/tot*100, 1) for k,v in res.items()}.items(),
                        key=lambda x: x[1], reverse=True)) if tot > 0 else res

shap_pct_global = agreger_shap(shap_df, VARS_F, NOMS_AFFICHAGE)

print(f"\n  CLASSEMENT SHAP GLOBAL (5 variables) :")
print(f"  {'Rang':<5} {'Feature':<22} {'Importance':>12}")
print("  " + "-"*42)
for rang, (feat, pct) in enumerate(shap_pct_global.items(), 1):
    bar = '█' * int(pct / 2)
    print(f"  {rang:<5} {feat:<22} {pct:>10.1f} %  {bar}")

# ── SHAP par saison ───────────────────────────────────────────────────────────
print(f"\n  CLASSEMENT SHAP PAR SAISON :")
shap_saison = {}
rows_saison = []
for s in SAISONS_ORDRE:
    mask = s_test == s
    if mask.sum() == 0: continue
    pct_s = agreger_shap(shap_df.iloc[mask], VARS_F, NOMS_AFFICHAGE)
    shap_saison[s] = pct_s
    print(f"\n  {s} (n={mask.sum()}) :")
    for rang, (feat, pct) in enumerate(pct_s.items(), 1):
        print(f"    {rang}. {feat:<22}  {pct:.1f} %")
        rows_saison.append({'Saison':s,'Rang':rang,'Feature':feat,'Importance (%)':pct})

# ── Sauvegarde Excel ──────────────────────────────────────────────────────────
chemin_xl = os.path.join(DOSSIER, 'shap_classement.xlsx')
rows_global = [{'Rang':i+1,'Feature':f,'Importance (%)':p}
               for i,(f,p) in enumerate(shap_pct_global.items())]
with pd.ExcelWriter(chemin_xl, engine='openpyxl') as w:
    pd.DataFrame(rows_global).to_excel(w, sheet_name='SHAP_Global', index=False)
    pd.DataFrame(rows_saison).to_excel(w, sheet_name='SHAP_Par_Saison', index=False)
print(f"\n[OK] Excel : {chemin_xl}")

# ── Figure 1 : Classement global SHAP % ──────────────────────────────────────
fig1, axes1 = plt.subplots(1, 2, figsize=(14, 6))
fig1.patch.set_facecolor('#F0F4FF')
fig1.suptitle("Classement des Features — SHAP\nStation Sidi Khelifa (Base Filtrée db4)",
              fontsize=13, fontweight='bold', color=C1)

# Bar chart global
ax1 = axes1[0]
ax1.set_facecolor('#F8FAFF')
noms_g = list(shap_pct_global.keys())
vals_g = list(shap_pct_global.values())
cols_g = [C4, C1, C1, C2, C2]
ax1.barh(range(len(noms_g)), vals_g[::-1], color=cols_g[::-1],
         edgecolor='white', linewidth=1, height=0.58)
ax1.set_yticks(range(len(noms_g)))
ax1.set_yticklabels(noms_g[::-1], fontsize=12, color=C1, fontweight='bold')
ax1.set_xlabel("Importance SHAP (%)", fontsize=11, color=C1)
ax1.set_title("Classement Global (5 Variables)", fontsize=12, fontweight='bold', color=C1)
ax1.spines[['top','right']].set_visible(False)
ax1.set_xlim(0, max(vals_g)*1.25)
for i, v in enumerate(vals_g[::-1]):
    ax1.text(v + max(vals_g)*0.01, i, f'{v:.1f}%', va='center',
             fontsize=11, color=C1, fontweight='bold')
ax1.tick_params(colors=C2)
ax1.grid(axis='x', alpha=0.25, color=C2)
ax1.text(vals_g[-1]/2, len(noms_g)-1, '★ N°1', va='center', ha='center',
         fontsize=9, color='white', fontweight='bold')

# Bar chart par saison
ax2 = axes1[1]
ax2.set_facecolor('#F8FAFF')
if shap_saison:
    saisons_disp = list(shap_saison.keys())
    features_ord = list(shap_pct_global.keys())
    x  = np.arange(len(features_ord))
    bw = 0.18
    palette = [C1, C2, C3, C4]
    for i, s in enumerate(saisons_disp):
        h = [shap_saison[s].get(f, 0) for f in features_ord]
        ax2.bar(x + i*bw, h, width=bw, label=s, color=palette[i],
                alpha=0.85, edgecolor='white', linewidth=0.7)
    ax2.set_xticks(x + bw*1.5)
    ax2.set_xticklabels(features_ord, rotation=22, ha='right', fontsize=10, color=C1)
    ax2.set_ylabel("Importance SHAP (%)", fontsize=11, color=C1)
    ax2.set_title("Importance SHAP par Saison", fontsize=12, fontweight='bold', color=C1)
    ax2.spines[['top','right']].set_visible(False)
    ax2.legend(fontsize=9.5, framealpha=0.85)
    ax2.tick_params(colors=C2)
    ax2.grid(axis='y', alpha=0.25, color=C2)

plt.tight_layout(rect=[0,0,1,0.92])
chemin_f1 = os.path.join(DOSSIER, 'shap_classement.png')
plt.savefig(chemin_f1, dpi=150, bbox_inches='tight', facecolor='#F0F4FF')
plt.close()
print(f"[OK] Figure 1 : {chemin_f1}")

# ── Figure 2 : Beeswarm (5 variables agrégées) ────────────────────────────────
print("  Generation Figure 2 : Beeswarm...")

# Créer un DataFrame SHAP avec uniquement les 5 variables agrégées
shap_5var = pd.DataFrame()
X_5var    = pd.DataFrame()
for vf in VARS_F:
    nom = NOMS_AFFICHAGE.get(vf, vf)
    cols_vf = [vf] + [f'{vf}_lag{l}' for l in [1,2,3]]
    cols_ok  = [c for c in cols_vf if c in X_test_df.columns]
    shap_5var[nom] = shap_df[cols_ok].sum(axis=1) * np.sign(
        pd.DataFrame(shap_vals, columns=FEATURES)[cols_ok].mean(axis=1).values + 1e-9)
    X_5var[nom] = X_test_df[vf].values if vf in X_test_df.columns else 0

fig2, ax2b = plt.subplots(figsize=(10, 6))
fig2.patch.set_facecolor('#F0F4FF')
plt.title("SHAP — Beeswarm (5 Variables Agrégées)\nStation Sidi Khelifa (XGBoost, Base Filtrée)",
          fontsize=12, fontweight='bold', color=C1, pad=12)

shap.summary_plot(shap_5var.values, X_5var,
                  feature_names=list(shap_5var.columns),
                  plot_type='dot', max_display=5, show=False)
ax = plt.gca()
ax.set_facecolor('#F8FAFF')
ax.spines[['top','right']].set_visible(False)
ax.tick_params(axis='y', colors=C1, labelsize=11)
ax.tick_params(axis='x', colors=C2)
ax.set_xlabel("Valeur SHAP (impact sur la prédiction AL2SO4)", fontsize=10, color=C1)

plt.tight_layout()
chemin_f2 = os.path.join(DOSSIER, 'shap_beeswarm.png')
plt.savefig(chemin_f2, dpi=150, bbox_inches='tight', facecolor='#F0F4FF')
plt.close()
print(f"[OK] Figure 2 : {chemin_f2}")

print(f"\n  TOP 5 FEATURES SHAP :")
for rang, (f, p) in enumerate(shap_pct_global.items(), 1):
    print(f"   {rang}. {f:<22}  {p:.1f} %")

print(f"\n[DONE] Classement SHAP termine.")
print("="*60)
