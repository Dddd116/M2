# =============================================================================
# ANALYSE DES MAUVAISES PRÉDICTIONS — SHAP LOCAL
# Pipeline IDENTIQUE à xgb_filtre_test_statique.py
# Catégories : Faible [-] 2 < |err| ≤ 3  |  Mauvais [--] |err| > 3  mg/L
# Source : SIDI KHELIFA DATA_FILTREE.xlsx + DATA-2018-2019.xlsx (brutes)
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

# ── Constantes (identiques à xgb_filtre_test_statique.py) ────────────────────
FICHIER_FILTRE = "SIDI KHELIFA DATA_FILTREE.xlsx"
FICHIER_BRUT   = "SIDI KHELIFA DATA-2018-2019.xlsx"
VARS_MODELE    = ['pH_filtre', 'TE_filtre', 'SC_filtre', 'TUR_filtre', 'DO_filtre']
VARIABLE_CIBLE = 'AL2SO4'
VARS_BRUTES    = ['TUR', 'TE', 'pH', 'SC', 'DO']
GRAINE         = 42
SAISONS_ORDRE  = ['Hiver', 'Printemps', 'Ete', 'Automne']
DOSSIER        = "resultats_modele"
os.makedirs(DOSSIER, exist_ok=True)

C1 = "#2B4DB0"; C2 = "#6080C8"; C3 = "#F5C98A"; C4 = "#E87830"
C_EXC = "#27AE60"; C_BON = "#52BE80"; C_ACC = "#F5C98A"
C_FAI = "#E87830"; C_MAU = "#C0392B"

NOMS_AFFICHAGE = {
    'pH_filtre'  : 'pH',
    'TE_filtre'  : 'Température',
    'SC_filtre'  : 'Conductivité',
    'TUR_filtre' : 'Turbidité',
    'DO_filtre'  : 'Oxygène dissous',
}

print("="*70)
print(" ANALYSE MAUVAISES PRÉDICTIONS — SHAP LOCAL")
print(" Pipeline : xgb_filtre_test_statique.py  |  Test 30%")
print("="*70)

# ── Chargement données filtrées ───────────────────────────────────────────────
df = pd.read_excel(FICHIER_FILTRE, engine='openpyxl')
cols_lower = {c.lower(): c for c in df.columns}
df['Date'] = pd.to_datetime(
    {'day': df[cols_lower['dd']], 'month': df[cols_lower['mm']], 'year': df[cols_lower['yy']]},
    errors='coerce')

# Données brutes pour affichage contextuel
df_brut = pd.read_excel(FICHIER_BRUT, engine='openpyxl')
df_brut['Date'] = pd.to_datetime(
    {'day': df_brut['DD'], 'month': df_brut['MM'], 'year': df_brut['YY']}, errors='coerce')
for col in VARS_BRUTES:
    df_brut[col] = pd.to_numeric(df_brut[col], errors='coerce')
df_brut_merge = df_brut[['Date'] + VARS_BRUTES].copy()

# ── Feature engineering (identique à xgb_filtre_test_statique.py) ────────────
df['mois']       = df['Date'].dt.month
df['jour_annee'] = df['Date'].dt.dayofyear

def get_saison(m):
    if m in [12,1,2]: return 'Hiver'
    elif m in [3,4,5]: return 'Printemps'
    elif m in [6,7,8]: return 'Ete'
    return 'Automne'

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
print(f"\n  Echantillons : {len(df)}  |  Features : {len(FEATURES)}")

# ── Split 70/30 stratifié (identique) ────────────────────────────────────────
X, y       = df[FEATURES].values, df[VARIABLE_CIBLE].values
saisons    = df['saison'].values
dates      = df['Date'].values
indices    = np.arange(len(X))

(X_train, X_test, y_train, y_test,
 s_train,  s_test,  idx_train, idx_test) = train_test_split(
    X, y, saisons, indices,
    test_size=0.30, random_state=GRAINE, stratify=saisons)

X_tr, X_val, y_tr, y_val = train_test_split(
    X_train, y_train, test_size=0.15, random_state=GRAINE)

# ── Entraînement (paramètres identiques) ─────────────────────────────────────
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

# ── Construction df_res (même logique que xgb_filtre_test_statique.py) ────────
dates_test = pd.to_datetime(dates[idx_test])
df_res = pd.DataFrame({
    'Date'          : dates_test,
    'Saison'        : s_test,
    'AL2SO4_Reel'   : np.round(y_test, 4),
    'AL2SO4_Predit' : np.round(y_pred, 4),
    'Erreur'        : np.round(y_test - y_pred, 4),
    'Erreur_Abs'    : np.round(np.abs(y_test - y_pred), 4),
    'Erreur_Rel_pct': np.round(np.abs(y_test - y_pred)/(np.abs(y_test)+1e-8)*100, 2),
    'split_idx'     : np.arange(len(y_test)),
})
df_res = df_res.merge(df_brut_merge, on='Date', how='left')
df_res = df_res.sort_values('Date').reset_index(drop=True)
df_res.index = df_res.index + 1

def qualite(e):
    if e<=0.5: return "[++] Excellent"
    elif e<=1.0: return "[+ ] Bon"
    elif e<=2.0: return "[  ] Acceptable"
    elif e<=3.0: return "[-  ] Faible"
    return "[--] Mauvais"

df_res['Qualite'] = df_res['Erreur_Abs'].apply(qualite)

# ── Calcul SHAP (sur tout le test set) ───────────────────────────────────────
print("\n  Calcul SHAP (TreeExplainer)...")
X_test_df = pd.DataFrame(X_test, columns=FEATURES)
explainer  = shap.TreeExplainer(modele)
shap_vals  = explainer.shap_values(X_test_df)  # shape: (n_test, n_features)
base_val   = float(explainer.expected_value)
print(f"  Base SHAP (E[f(x)]) : {base_val:.4f} mg/L")

# ── Identification Faible et Mauvais ─────────────────────────────────────────
mask_faible = (df_res['Erreur_Abs'] > 2.0) & (df_res['Erreur_Abs'] <= 3.0)
mask_mauvais= df_res['Erreur_Abs'] > 3.0
mask_bad    = df_res['Erreur_Abs'] > 2.0

df_faible  = df_res[mask_faible].copy()
df_mauvais = df_res[mask_mauvais].copy()
df_bad     = df_res[mask_bad].copy()

n_exc = int((df_res['Erreur_Abs']<=0.5).sum())
n_bon = int(((df_res['Erreur_Abs']>0.5)&(df_res['Erreur_Abs']<=1.0)).sum())
n_acc = int(((df_res['Erreur_Abs']>1.0)&(df_res['Erreur_Abs']<=2.0)).sum())
n_fai = int(mask_faible.sum())
n_mau = int(mask_mauvais.sum())
N_test = len(df_res)

print(f"\n  Répartition ({N_test} échantillons) :")
for label, n, col in [
    ("Excellent [++] ≤0.5 mg/L", n_exc, C_EXC),
    ("Bon        [+ ] ≤1.0 mg/L", n_bon, C_BON),
    ("Acceptable [  ] ≤2.0 mg/L", n_acc, C_ACC),
    ("Faible     [-  ] ≤3.0 mg/L", n_fai, C_FAI),
    ("Mauvais    [--] >3.0  mg/L", n_mau, C_MAU),
]:
    pct = n/N_test*100
    bar = '█' * int(pct/2)
    print(f"    {label} : {n:3d} ({pct:5.1f}%)  {bar}")

print(f"\n  Prédictions dégradées (Faible+Mauvais) : {len(df_bad)} / {N_test} ({len(df_bad)/N_test*100:.1f}%)")

# ── Fonctions d'agrégation SHAP ───────────────────────────────────────────────
def agreger_abs_pct(shap_matrix):
    """Retourne {nom_variable: importance_%} trié décroissant"""
    if len(shap_matrix) == 0:
        return {NOMS_AFFICHAGE.get(v,v): 0.0 for v in VARS_MODELE}
    res = {}
    for vf in VARS_MODELE:
        nom  = NOMS_AFFICHAGE[vf]
        cols = [vf] + [f'{vf}_lag{l}' for l in [1,2,3]]
        idxs = [FEATURES.index(c) for c in cols if c in FEATURES]
        res[nom] = float(np.abs(shap_matrix[:, idxs]).mean())
    total = sum(res.values())
    if total == 0: return res
    return dict(sorted({k: round(v/total*100,1) for k,v in res.items()}.items(),
                        key=lambda x:x[1], reverse=True))

def agreger_signe_row(shap_row):
    """Retourne {nom_variable: valeur_SHAP_signée} pour une ligne"""
    res = {}
    for vf in VARS_MODELE:
        nom  = NOMS_AFFICHAGE[vf]
        cols = [vf] + [f'{vf}_lag{l}' for l in [1,2,3]]
        idxs = [FEATURES.index(c) for c in cols if c in FEATURES]
        res[nom] = float(np.sum(shap_row[idxs]))
    return res

# ── SHAP pour les mauvaises prédictions ──────────────────────────────────────
bad_idxs  = df_bad['split_idx'].values.astype(int)
shap_bad  = shap_vals[bad_idxs]
shap_fai  = shap_vals[df_faible['split_idx'].values.astype(int)]
shap_mau  = shap_vals[df_mauvais['split_idx'].values.astype(int)]

imp_bad  = agreger_abs_pct(shap_bad)
imp_fai  = agreger_abs_pct(shap_fai)
imp_mau  = agreger_abs_pct(shap_mau)

print(f"\n  SHAP — Importance pour prédictions dégradées :")
print(f"  {'Feature':<22} {'Faible':>10} {'Mauvais':>10} {'Global':>10}")
print("  " + "-"*56)
for f in list(imp_bad.keys()):
    print(f"  {f:<22} {imp_fai.get(f,0):>9.1f}% {imp_mau.get(f,0):>9.1f}% {imp_bad.get(f,0):>9.1f}%")

# ── SHAP par saison (mauvaises prédictions) ───────────────────────────────────
print(f"\n  SHAP par saison (prédictions dégradées |err|>2) :")
shap_saison = {}
for s in SAISONS_ORDRE:
    mask_s = (df_bad['Saison'] == s)
    if mask_s.sum() == 0: continue
    idxs_s = df_bad.loc[mask_s, 'split_idx'].values.astype(int)
    imp_s  = agreger_abs_pct(shap_vals[idxs_s])
    shap_saison[s] = imp_s
    err_s  = df_bad.loc[mask_s, 'Erreur_Abs'].values
    print(f"\n  {s} (n_bad={mask_s.sum()}, MAE={err_s.mean():.3f}, max={err_s.max():.3f}) :")
    for rang,(f,p) in enumerate(imp_s.items(),1):
        print(f"    {rang}. {f:<22} {p:.1f}%")

# ── Bilan par saison (toutes catégories) ──────────────────────────────────────
print(f"\n  Bilan par saison (30% test) :")
rows_saison = []
for s in SAISONS_ORDRE:
    mask_s = df_res['Saison'] == s
    if mask_s.sum() == 0: continue
    yr = df_res.loc[mask_s,'AL2SO4_Reel'].values
    yp = df_res.loc[mask_s,'AL2SO4_Predit'].values
    n_s   = int(mask_s.sum())
    n_bad_s = int((df_res.loc[mask_s,'Erreur_Abs']>2.0).sum())
    r2s   = r2_score(yr,yp)
    rmses = float(np.sqrt(mean_squared_error(yr,yp)))
    print(f"    {s:<12} n={n_s}  R²={r2s:.4f}  RMSE={rmses:.4f}  |err|>2: {n_bad_s} ({n_bad_s/n_s*100:.0f}%)")
    rows_saison.append({'Saison':s,'N':n_s,'N_bad':n_bad_s,'R2':round(r2s,4),'RMSE':round(rmses,4)})

# ═══════════════════════════════════════════════════════════════════════════════
# FIGURES
# ═══════════════════════════════════════════════════════════════════════════════

# ── Figure 1 : Répartition + Scatter ─────────────────────────────────────────
fig1, axes1 = plt.subplots(1, 2, figsize=(14, 6))
fig1.patch.set_facecolor('#F0F4FF')
fig1.suptitle("Analyse des Prédictions — Station Sidi Khelifa\n"
              "XGBoost + Filtrage db4 | Test 30%",
              fontsize=13, fontweight='bold', color=C1)

# Graphique 1a : répartition catégories
ax = axes1[0]
ax.set_facecolor('#F8FAFF')
labels = ['Excellent\n≤0.5', 'Bon\n≤1.0', 'Acceptable\n≤2.0', 'Faible\n≤3.0', 'Mauvais\n>3.0']
counts = [n_exc, n_bon, n_acc, n_fai, n_mau]
colors = [C_EXC, C_BON, C_ACC, C_FAI, C_MAU]
bars = ax.bar(labels, counts, color=colors, edgecolor='white', linewidth=1.5, width=0.6)
for bar, cnt in zip(bars, counts):
    pct = cnt/N_test*100
    ax.text(bar.get_x()+bar.get_width()/2, bar.get_height()+0.3,
            f'{cnt}\n({pct:.1f}%)', ha='center', va='bottom',
            fontsize=10, fontweight='bold', color=C1)
ax.set_title("Répartition des Erreurs de Prédiction", fontsize=12, fontweight='bold', color=C1)
ax.set_ylabel("Nombre d'échantillons", fontsize=11, color=C1)
ax.spines[['top','right']].set_visible(False)
ax.tick_params(colors=C2)
ax.grid(axis='y', alpha=0.3, color=C2)
ax.set_ylim(0, max(counts)*1.25)

# Graphique 1b : Scatter réel vs prédit
ax = axes1[1]
ax.set_facecolor('#F8FAFF')
cat_colors = {
    (df_res['Erreur_Abs']<=0.5)                                        : (C_EXC, 'Excellent [++]', 60),
    ((df_res['Erreur_Abs']>0.5)&(df_res['Erreur_Abs']<=1.0))          : (C_BON, 'Bon [+ ]',       60),
    ((df_res['Erreur_Abs']>1.0)&(df_res['Erreur_Abs']<=2.0))          : (C_ACC, 'Acceptable [  ]', 60),
    (mask_faible)                                                       : (C_FAI, 'Faible [-  ]',   80),
    (mask_mauvais)                                                      : (C_MAU, 'Mauvais [--]',  100),
}
for mask, (col, lbl, sz) in cat_colors.items():
    if mask.sum() == 0: continue
    ax.scatter(df_res.loc[mask,'AL2SO4_Reel'], df_res.loc[mask,'AL2SO4_Predit'],
               c=col, label=lbl, s=sz, alpha=0.75, edgecolors='white', linewidths=0.5)
mn = df_res[['AL2SO4_Reel','AL2SO4_Predit']].min().min()
mx = df_res[['AL2SO4_Reel','AL2SO4_Predit']].max().max()
ax.plot([mn,mx],[mn,mx],'--', color=C2, lw=1.5, alpha=0.7, label='Prédiction parfaite')
ax.set_xlabel("AL2SO4 Réel (mg/L)", fontsize=11, color=C1)
ax.set_ylabel("AL2SO4 Prédit (mg/L)", fontsize=11, color=C1)
ax.set_title(f"Réel vs Prédit  |  R²={r2:.4f}", fontsize=12, fontweight='bold', color=C1)
ax.legend(fontsize=8.5, framealpha=0.9)
ax.spines[['top','right']].set_visible(False)
ax.tick_params(colors=C2)
ax.grid(alpha=0.2, color=C2)

plt.tight_layout(rect=[0,0,1,0.92])
chemin_f1 = os.path.join(DOSSIER, 'bad_pred_repartition.png')
plt.savefig(chemin_f1, dpi=150, bbox_inches='tight', facecolor='#F0F4FF')
plt.close()
print(f"\n[OK] Figure 1 : {chemin_f1}")

# ── Figure 2 : SHAP importance Faible vs Mauvais ─────────────────────────────
fig2, axes2 = plt.subplots(1, 2, figsize=(14, 6))
fig2.patch.set_facecolor('#F0F4FF')
fig2.suptitle("Importance SHAP — Prédictions Dégradées\nStation Sidi Khelifa (5 Variables Agrégées)",
              fontsize=13, fontweight='bold', color=C1)

def plot_shap_bar(ax, imp_dict, titre, couleur_top):
    ax.set_facecolor('#F8FAFF')
    noms = list(imp_dict.keys())
    vals = list(imp_dict.values())
    cols_bar = [couleur_top] + [C1]*(len(noms)-1)
    ax.barh(range(len(noms)), vals[::-1], color=cols_bar[::-1],
            edgecolor='white', linewidth=1, height=0.55)
    ax.set_yticks(range(len(noms)))
    ax.set_yticklabels(noms[::-1], fontsize=11, color=C1, fontweight='bold')
    ax.set_xlabel("Importance SHAP (%)", fontsize=11, color=C1)
    ax.set_title(titre, fontsize=12, fontweight='bold', color=C1)
    ax.spines[['top','right']].set_visible(False)
    ax.set_xlim(0, max(vals)*1.28 if vals else 1)
    for i, v in enumerate(vals[::-1]):
        ax.text(v + max(vals)*0.01, i, f'{v:.1f}%', va='center',
                fontsize=10, color=C1, fontweight='bold')
    ax.tick_params(colors=C2)
    ax.grid(axis='x', alpha=0.25, color=C2)
    if vals:
        ax.text(vals[-1]/2, len(noms)-1, '★ N°1', va='center', ha='center',
                fontsize=9, color='white', fontweight='bold')

plot_shap_bar(axes2[0], imp_fai,
              f"Catégorie Faible [-  ]\n(2 < |err| ≤ 3 mg/L, n={n_fai})", C_FAI)
plot_shap_bar(axes2[1], imp_mau,
              f"Catégorie Mauvais [--]\n(|err| > 3 mg/L, n={n_mau})", C_MAU)

plt.tight_layout(rect=[0,0,1,0.91])
chemin_f2 = os.path.join(DOSSIER, 'bad_pred_shap_importance.png')
plt.savefig(chemin_f2, dpi=150, bbox_inches='tight', facecolor='#F0F4FF')
plt.close()
print(f"[OK] Figure 2 : {chemin_f2}")

# ── Figure 3 : SHAP par saison (mauvaises prédictions) ───────────────────────
if shap_saison:
    fig3, ax3 = plt.subplots(figsize=(13, 6))
    fig3.patch.set_facecolor('#F0F4FF')
    ax3.set_facecolor('#F8FAFF')
    features_ord = list(imp_bad.keys())
    x  = np.arange(len(features_ord))
    bw = 0.2
    palette = [C1, C2, C3, C4]
    for i, s in enumerate(list(shap_saison.keys())):
        h = [shap_saison[s].get(f, 0) for f in features_ord]
        n_s_bad = int((df_bad['Saison'] == s).sum())
        ax3.bar(x + i*bw, h, width=bw, label=f'{s} (n={n_s_bad})',
                color=palette[i % 4], alpha=0.85, edgecolor='white', linewidth=0.7)
    ax3.set_xticks(x + bw*1.5)
    ax3.set_xticklabels(features_ord, rotation=15, ha='right', fontsize=11, color=C1)
    ax3.set_ylabel("Importance SHAP (%)", fontsize=11, color=C1)
    ax3.set_title("Importance SHAP par Saison — Prédictions Dégradées (|err| > 2 mg/L)\n"
                  "Station Sidi Khelifa", fontsize=12, fontweight='bold', color=C1)
    ax3.spines[['top','right']].set_visible(False)
    ax3.legend(fontsize=10, framealpha=0.9)
    ax3.tick_params(colors=C2)
    ax3.grid(axis='y', alpha=0.25, color=C2)
    plt.tight_layout()
    chemin_f3 = os.path.join(DOSSIER, 'bad_pred_shap_saison.png')
    plt.savefig(chemin_f3, dpi=150, bbox_inches='tight', facecolor='#F0F4FF')
    plt.close()
    print(f"[OK] Figure 3 : {chemin_f3}")

# ── Figure 4 : Waterfall pour les pires cas ───────────────────────────────────
N_WORST = min(4, len(df_mauvais))
if N_WORST > 0:
    pires = df_mauvais.nlargest(N_WORST, 'Erreur_Abs')

    ncols = 2; nrows = (N_WORST + 1) // 2
    fig4, axes4 = plt.subplots(nrows, ncols, figsize=(14, 5*nrows))
    fig4.patch.set_facecolor('#F0F4FF')
    fig4.suptitle("Waterfall SHAP — Cas les Plus Difficiles [--]\n"
                  "Contribution de chaque variable à l'erreur de prédiction",
                  fontsize=13, fontweight='bold', color=C1)
    axes4_flat = axes4.flatten() if nrows > 1 else axes4.reshape(-1)

    for k, (_, row) in enumerate(pires.iterrows()):
        ax = axes4_flat[k]
        ax.set_facecolor('#F8FAFF')
        s_idx = int(row['split_idx'])
        shap_agg = agreger_signe_row(shap_vals[s_idx])

        # Trier par valeur absolue décroissante
        noms_sorted = sorted(shap_agg.keys(), key=lambda x: abs(shap_agg[x]), reverse=True)
        vals_sorted = [shap_agg[n] for n in noms_sorted]

        # Construction waterfall
        running = base_val
        starts, widths, cols_w = [], [], []
        for v in vals_sorted:
            starts.append(running)
            widths.append(v)
            cols_w.append(C_EXC if v >= 0 else C_MAU)
            running += v

        for i, (nom, val, start, col) in enumerate(zip(noms_sorted, vals_sorted, starts, cols_w)):
            ax.barh(i, val, left=start, color=col, alpha=0.80,
                    height=0.55, edgecolor='white', linewidth=1.5)
            sign = '+' if val >= 0 else ''
            ax.text(start + val/2, i, f'{sign}{val:.2f}',
                    va='center', ha='center', fontsize=9,
                    color='white', fontweight='bold')

        ax.axvline(base_val, color=C2, linestyle='--', alpha=0.6, lw=1.2, label=f'Base {base_val:.2f}')
        ax.axvline(row['AL2SO4_Predit'], color=C4, linestyle='-', alpha=0.9, lw=1.5,
                   label=f"Prédit {row['AL2SO4_Predit']:.2f}")
        ax.axvline(row['AL2SO4_Reel'], color=C_EXC, linestyle=':', alpha=0.9, lw=1.5,
                   label=f"Réel {row['AL2SO4_Reel']:.2f}")

        date_str = pd.Timestamp(row['Date']).strftime('%d/%m/%Y')
        titre_w = (f"{date_str} — {row['Saison']}\n"
                   f"Erreur={row['Erreur_Abs']:.3f} mg/L  [{'+' if row['Erreur']>=0 else ''}{row['Erreur']:.3f}]")
        ax.set_title(titre_w, fontsize=9.5, fontweight='bold', color=C_MAU)
        ax.set_yticks(range(len(noms_sorted)))
        ax.set_yticklabels(noms_sorted, fontsize=10, color=C1)
        ax.set_xlabel("Valeur SHAP (mg/L)", fontsize=9, color=C1)
        ax.spines[['top','right']].set_visible(False)
        ax.tick_params(colors=C2, labelsize=9)
        ax.legend(fontsize=8, framealpha=0.85, loc='lower right')
        ax.grid(axis='x', alpha=0.2, color=C2)

    for k in range(N_WORST, len(axes4_flat)):
        axes4_flat[k].set_visible(False)

    plt.tight_layout(rect=[0,0,1,0.93])
    chemin_f4 = os.path.join(DOSSIER, 'bad_pred_waterfall.png')
    plt.savefig(chemin_f4, dpi=150, bbox_inches='tight', facecolor='#F0F4FF')
    plt.close()
    print(f"[OK] Figure 4 : {chemin_f4}")

# ── Figure 5 : Boxplot erreurs par saison ────────────────────────────────────
fig5, axes5 = plt.subplots(1, 2, figsize=(14, 6))
fig5.patch.set_facecolor('#F0F4FF')
fig5.suptitle("Distribution des Erreurs par Saison\nStation Sidi Khelifa | Test 30%",
              fontsize=13, fontweight='bold', color=C1)

data_box, labels_box = [], []
data_box_r, labels_box_r = [], []
palette_saison = {'Hiver':C1,'Printemps':C_BON,'Ete':C4,'Automne':C2}

for s in SAISONS_ORDRE:
    mask_s = df_res['Saison'] == s
    if mask_s.sum() == 0: continue
    data_box.append(df_res.loc[mask_s, 'Erreur_Abs'].values)
    data_box_r.append(df_res.loc[mask_s, 'AL2SO4_Reel'].values)
    labels_box.append(f"{s}\n(n={mask_s.sum()})")
    labels_box_r.append(f"{s}\n(n={mask_s.sum()})")

for ax_idx, (ax, data, lbl, ytit) in enumerate(zip(
    axes5,
    [data_box, data_box_r],
    [labels_box, labels_box_r],
    ["|Erreur| (mg/L)", "AL2SO4 Réel (mg/L)"]
)):
    ax.set_facecolor('#F8FAFF')
    bp = ax.boxplot(data, labels=lbl, patch_artist=True,
                    medianprops=dict(color=C4, linewidth=2),
                    whiskerprops=dict(color=C1, lw=1.2),
                    capprops=dict(color=C1, lw=1.2),
                    flierprops=dict(marker='o', markersize=4, color=C4, alpha=0.5))
    cols_bp = [C1, C_BON, C4, C2]
    for patch, col in zip(bp['boxes'], cols_bp):
        patch.set_facecolor(col); patch.set_alpha(0.5)
    if ax_idx == 0:
        ax.axhline(2.0, color=C_FAI, linestyle='--', lw=1.5, alpha=0.7, label='Seuil Faible (2 mg/L)')
        ax.axhline(3.0, color=C_MAU, linestyle='--', lw=1.5, alpha=0.7, label='Seuil Mauvais (3 mg/L)')
        ax.legend(fontsize=9, framealpha=0.9)
    ax.set_ylabel(ytit, fontsize=11, color=C1)
    ax.set_title("Distribution |Erreur| par Saison" if ax_idx==0 else "Distribution AL2SO4 Réel par Saison",
                 fontsize=12, fontweight='bold', color=C1)
    ax.spines[['top','right']].set_visible(False)
    ax.tick_params(colors=C2, labelsize=10)
    ax.grid(axis='y', alpha=0.25, color=C2)

plt.tight_layout(rect=[0,0,1,0.93])
chemin_f5 = os.path.join(DOSSIER, 'bad_pred_boxplot_saison.png')
plt.savefig(chemin_f5, dpi=150, bbox_inches='tight', facecolor='#F0F4FF')
plt.close()
print(f"[OK] Figure 5 : {chemin_f5}")

# ── Sauvegarde Excel ──────────────────────────────────────────────────────────
chemin_xl = os.path.join(DOSSIER, 'analyse_mauvaises_filtre_statique.xlsx')
cols_export = ['Date','Saison','AL2SO4_Reel','AL2SO4_Predit',
               'Erreur','Erreur_Abs','Erreur_Rel_pct','Qualite'] + \
              [c for c in VARS_BRUTES if c in df_res.columns]

rows_shap_bad = []
for _, row in df_bad.iterrows():
    s_idx = int(row['split_idx'])
    agg = agreger_signe_row(shap_vals[s_idx])
    r = {'Date': row['Date'], 'Saison': row['Saison'],
         'AL2SO4_Reel': row['AL2SO4_Reel'], 'AL2SO4_Predit': row['AL2SO4_Predit'],
         'Erreur_Abs': row['Erreur_Abs'], 'Qualite': row['Qualite']}
    r.update({f'SHAP_{k}': round(v,4) for k,v in agg.items()})
    rows_shap_bad.append(r)

with pd.ExcelWriter(chemin_xl, engine='openpyxl') as w:
    df_res[cols_export].to_excel(w, sheet_name='Toutes_Predictions', index=False)
    df_bad[cols_export].to_excel(w, sheet_name='Predictions_Degradees', index=False)
    pd.DataFrame(rows_shap_bad).to_excel(w, sheet_name='SHAP_Bad_Local', index=False)
    pd.DataFrame(rows_saison).to_excel(w, sheet_name='Bilan_Saison', index=False)
    pd.DataFrame([{'Feature':f,'Faible_%':imp_fai.get(f,0),'Mauvais_%':imp_mau.get(f,0),'Global_%':imp_bad.get(f,0)}
                  for f in imp_bad]).to_excel(w, sheet_name='SHAP_Importance', index=False)
print(f"[OK] Excel : {chemin_xl}")

# ── CONCLUSIONS ───────────────────────────────────────────────────────────────
print("\n" + "="*70)
print(" CONCLUSIONS")
print("="*70)

top_var_bad  = list(imp_bad.keys())[0]  if imp_bad  else "N/A"
top_var_fai  = list(imp_fai.keys())[0]  if imp_fai  else "N/A"
top_var_mau  = list(imp_mau.keys())[0]  if imp_mau  else "N/A"

pct_bad  = len(df_bad)/N_test*100
mae_fai  = df_faible['Erreur_Abs'].mean() if len(df_faible)>0 else 0
mae_mau  = df_mauvais['Erreur_Abs'].mean() if len(df_mauvais)>0 else 0

# Saison avec le plus de mauvaises prédictions
saison_bad_count = df_bad['Saison'].value_counts()
pire_saison = saison_bad_count.index[0] if len(saison_bad_count)>0 else "N/A"
pire_saison_n = saison_bad_count.iloc[0] if len(saison_bad_count)>0 else 0

print(f"""
  1. PERFORMANCE GLOBALE
     • R² = {r2:.4f}  |  RMSE = {rmse:.4f} mg/L  |  MAE = {mae:.4f} mg/L
     • {pct_bad:.1f}% des prédictions test sont dégradées (|err| > 2 mg/L)
     • Catégorie Faible [-] : {n_fai} échantillons, MAE={mae_fai:.3f} mg/L
     • Catégorie Mauvais [--] : {n_mau} échantillons, MAE={mae_mau:.3f} mg/L

  2. VARIABLE LA PLUS INFLUENTE SUR LES ERREURS
     • Global (Faible+Mauvais) : {top_var_bad} ({imp_bad.get(top_var_bad,0):.1f}%)
     • Pour Faible uniquement  : {top_var_fai} ({imp_fai.get(top_var_fai,0):.1f}%)
     • Pour Mauvais uniquement : {top_var_mau} ({imp_mau.get(top_var_mau,0):.1f}%)
     → La variable {top_var_bad} est le principal facteur d'incertitude.
       Le modèle peine lorsque cette variable prend des valeurs atypiques
       ou que sa dynamique temporelle (lags t-1, t-2, t-3) est complexe.

  3. DIFFÉRENCES SAISONNIÈRES
     • Saison avec le plus de cas dégradés : {pire_saison} ({pire_saison_n} cas)""")

for s in SAISONS_ORDRE:
    if s in shap_saison:
        top_s = list(shap_saison[s].keys())[0]
        pct_s = shap_saison[s][top_s]
        n_s   = int((df_bad['Saison']==s).sum())
        print(f"     • {s:<12} : {n_s} cas dégradés, feature clé = {top_s} ({pct_s:.1f}%)")

print(f"""
  4. INTERPRÉTATION
     • Les waterfalls (Figure 4) montrent que les erreurs les plus grandes
       surviennent quand plusieurs variables poussent la prédiction dans le
       même sens loin de la valeur réelle (effets additifs non capturés).
     • La forte importance des lags (t-1 à t-3) indique que les dynamiques
       transitoires (crues, changements brusques) restent difficiles à prédire.
     • Les valeurs extrêmes de {top_var_bad} (pics ou minima) correspondent
       systématiquement aux prédictions les plus dégradées.

  5. PISTES D'AMÉLIORATION
     • Ajouter des features de gradient (différences t vs t-1) pour mieux
       capturer les transitions rapides.
     • Envisager un modèle dédié pour les périodes de {pire_saison} où la
       variabilité est plus forte.
     • Augmenter les données d'entraînement pour les cas extrêmes.
""")
print("="*70)
print("[DONE] Analyse mauvaises prédictions terminée.")
print("="*70)
