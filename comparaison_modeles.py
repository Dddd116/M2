# =============================================================================
# COMPARAISON DES MODÈLES - XGBoost | Random Forest | MLP
# Base de données originale : SIDI KHELIFA DATA-2018-2019.xlsx
# Métriques : R2  |  RMSE  |  MAE
# Couleurs : #2B4DB0 | #6080C8 | #F5C98A | #E87830
# =============================================================================
import pandas as pd, numpy as np, os, time, warnings
warnings.filterwarnings('ignore')
import matplotlib.pyplot as plt
import matplotlib.patches as mpatches
from matplotlib.gridspec import GridSpec
from sklearn.model_selection import train_test_split
from sklearn.metrics import r2_score, mean_squared_error, mean_absolute_error
from sklearn.ensemble import RandomForestRegressor
from sklearn.neural_network import MLPRegressor
from sklearn.preprocessing import StandardScaler
from sklearn.pipeline import Pipeline
import xgboost as xgb

# ── Constantes ────────────────────────────────────────────────────────────────
FICHIER       = "SIDI KHELIFA DATA-2018-2019.xlsx"
VARS          = ['TUR', 'TE', 'pH', 'SC', 'DO']
VARIABLE_CIBLE= 'AL2SO4'
GRAINE        = 42
SAISONS_ORDRE = ['Hiver', 'Printemps', 'Ete', 'Automne']
DOSSIER       = "resultats_modele"
os.makedirs(DOSSIER, exist_ok=True)

C1 = "#2B4DB0"; C2 = "#6080C8"; C3 = "#F5C98A"; C4 = "#E87830"
C_XGB = C1;  C_RF = "#27AE60";  C_MLP = C4
C_XGB2= C2;  C_RF2= "#52BE80";  C_MLP2= C3
CT = "#1A2A5E"  # Couleur Texte
CE = "#C0392B"  # Couleur Erreur
CB = "#DCE4F5"  # Couleur Bordure / Grille
CM = "#8090B0"  # Couleur Métriques

NOM_MODELES = ['XGBoost', 'Random Forest', 'MLP']
COLS_MOD    = [C_XGB, C_RF, C_MLP]

print("="*72)
print(" COMPARAISON DES MODÈLES - Station Sidi Khelifa")
print(" XGBoost  |  Random Forest  |  MLP (Réseau de neurones)")
print(" Base originale : SIDI KHELIFA DATA-2018-2019.xlsx")
print("="*72)

# ── Chargement données originales ─────────────────────────────────────────────
df = pd.read_excel(FICHIER, engine='openpyxl')
df.columns = [c.strip() for c in df.columns]

# Détection colonnes date (insensible à la casse)
col_map = {c.upper(): c for c in df.columns}
dd = col_map.get('DD', col_map.get('DD'))
mm = col_map.get('MM', col_map.get('MM'))
yy = col_map.get('YY', col_map.get('YY'))
df['Date'] = pd.to_datetime(
    {'day': df[dd], 'month': df[mm], 'year': df[yy]}, errors='coerce')

for c in VARS + [VARIABLE_CIBLE]:
    df[c] = pd.to_numeric(df[c], errors='coerce')
df[VARS + [VARIABLE_CIBLE]] = df[VARS + [VARIABLE_CIBLE]].interpolate(
    method='linear', limit_direction='both')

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

for v in VARS:
    for l in [1,2,3]:
        df[f'{v}_lag{l}'] = df[v].shift(l)

lag_cols = [f'{v}_lag{l}' for v in VARS for l in [1,2,3]]
FEATURES  = VARS + lag_cols + ['mois_sin','mois_cos','jour_annee']
needed    = VARS + [VARIABLE_CIBLE] + lag_cols + ['mois','jour_annee','saison','mois_sin','mois_cos']
df.dropna(subset=needed, inplace=True)
df.reset_index(drop=True, inplace=True)

print(f"\n  Echantillons : {len(df)}  |  Features : {len(FEATURES)}")
print(f"  Variables    : {', '.join(VARS)}")

# ── Split 70/30 stratifié ────────────────────────────────────────────────────
X, y       = df[FEATURES].values, df[VARIABLE_CIBLE].values
saisons    = df['saison'].values
indices    = np.arange(len(X))

(X_train, X_test, y_train, y_test,
 s_train,  s_test, idx_train, idx_test) = train_test_split(
    X, y, saisons, indices,
    test_size=0.30, random_state=GRAINE, stratify=saisons)

print(f"  Split        : {len(X_train)} train  /  {len(X_test)} test (30%)\n")

# ── Définition des modèles ────────────────────────────────────────────────────
# XGBoost nécessite un validation set séparé pour early stopping
X_tr_xgb, X_val_xgb, y_tr_xgb, y_val_xgb = train_test_split(
    X_train, y_train, test_size=0.15, random_state=GRAINE)

modele_xgb = xgb.XGBRegressor(
    n_estimators=1000, max_depth=5, learning_rate=0.05,
    subsample=0.8, colsample_bytree=0.8, reg_alpha=0.1,
    reg_lambda=1.0, min_child_weight=3, gamma=0.1,
    random_state=GRAINE, n_jobs=-1, early_stopping_rounds=50)

modele_rf = RandomForestRegressor(
    n_estimators=500, max_depth=12, min_samples_leaf=3,
    max_features='sqrt', random_state=GRAINE, n_jobs=-1)

modele_mlp = Pipeline([
    ('scaler', StandardScaler()),
    ('mlp', MLPRegressor(
        hidden_layer_sizes=(128, 64, 32),
        activation='relu',
        solver='adam',
        alpha=0.001,
        learning_rate='adaptive',
        max_iter=800,
        random_state=GRAINE,
        early_stopping=True,
        validation_fraction=0.15,
        n_iter_no_change=25,
        tol=1e-4,
    ))
])

# ── Entraînement et évaluation ────────────────────────────────────────────────
resultats  = {}
y_preds    = {}

configs = [
    ('XGBoost',      modele_xgb, True),
    ('Random Forest',modele_rf,  False),
    ('MLP',          modele_mlp, False),
]

for nom, modele, is_xgb in configs:
    print(f"  Entraînement {nom}...", end='', flush=True)
    t0 = time.time()

    if is_xgb:
        modele.fit(X_tr_xgb, y_tr_xgb,
                   eval_set=[(X_tr_xgb, y_tr_xgb),(X_val_xgb, y_val_xgb)],
                   verbose=False)
    else:
        modele.fit(X_train, y_train)

    t_train = time.time() - t0

    y_pred = modele.predict(X_test)
    r2   = r2_score(y_test, y_pred)
    rmse = float(np.sqrt(mean_squared_error(y_test, y_pred)))
    mae  = float(mean_absolute_error(y_test, y_pred))

    resultats[nom] = {'R2':r2, 'RMSE':rmse, 'MAE':mae, 'Temps':round(t_train,1)}
    y_preds[nom]   = y_pred

    extra = ""
    if is_xgb and hasattr(modele, 'best_iteration'):
        extra = f"  (best iter={modele.best_iteration})"
    if nom == 'MLP':
        n_iter = modele.named_steps['mlp'].n_iter_
        extra = f"  (epochs={n_iter})"

    print(f"  {t_train:.1f}s{extra}")
    print(f"    R2 = {r2:.4f}   RMSE = {rmse:.4f} mg/L   MAE = {mae:.4f} mg/L")

# ── Tableau comparatif ────────────────────────────────────────────────────────
print(f"\n{'='*60}")
print(f"  TABLEAU COMPARATIF - Test 30% ({len(y_test)} échantillons)")
print(f"{'='*60}")
print(f"  {'Modèle':<18} {'R2':>8} {'RMSE (mg/L)':>13} {'MAE (mg/L)':>12} {'Temps (s)':>10}")
print(f"  {'-'*58}")

# Tri par R2 décroissant
ordre = sorted(NOM_MODELES, key=lambda n: resultats[n]['R2'], reverse=True)
for rang, nom in enumerate(ordre, 1):
    r = resultats[nom]
    marker = " [BEST]" if rang == 1 else "       "
    print(f"  {rang}. {nom:<16} {r['R2']:>8.4f} {r['RMSE']:>13.4f} {r['MAE']:>12.4f} {r['Temps']:>10.1f}{marker}")

best = ordre[0]
print(f"\n  Meilleur modèle : {best}")
print(f"  Gain R2 vs 2e   : {resultats[best]['R2']-resultats[ordre[1]]['R2']:+.4f}")
print(f"{'='*60}")

# ── Performance par saison pour chaque modèle ────────────────────────────────
print(f"\n  PERFORMANCE PAR SAISON :")
rows_saison = []
for s in SAISONS_ORDRE:
    mask = s_test == s
    if mask.sum() == 0: continue
    yr = y_test[mask]
    print(f"\n  {s} (n={mask.sum()}) :")
    for nom in NOM_MODELES:
        yp = y_preds[nom][mask]
        r2s = r2_score(yr, yp)
        rmse_s = float(np.sqrt(mean_squared_error(yr, yp)))
        mae_s  = float(mean_absolute_error(yr, yp))
        print(f"    {nom:<18} R2={r2s:.4f}  RMSE={rmse_s:.4f}  MAE={mae_s:.4f}")
        rows_saison.append({'Saison':s, 'Modele':nom,
                            'N':int(mask.sum()), 'R2':round(r2s,4),
                            'RMSE':round(rmse_s,4), 'MAE':round(mae_s,4)})

# ── Répartition erreurs par catégorie ────────────────────────────────────────
def compter_categories(y_true, y_pred_arr):
    err = np.abs(y_true - y_pred_arr)
    return {
        'Excellent': int((err<=0.5).sum()),
        'Bon':       int(((err>0.5)&(err<=1.0)).sum()),
        'Acceptable':int(((err>1.0)&(err<=2.0)).sum()),
        'Faible':    int(((err>2.0)&(err<=3.0)).sum()),
        'Mauvais':   int((err>3.0).sum()),
    }

print(f"\n  RÉPARTITION DES ERREURS :")
cats_all = {}
for nom in NOM_MODELES:
    cats = compter_categories(y_test, y_preds[nom])
    cats_all[nom] = cats
    n_bad = cats['Faible'] + cats['Mauvais']
    print(f"  {nom:<18} : Excellent={cats['Excellent']}  Bon={cats['Bon']}"
          f"  Acceptable={cats['Acceptable']}  Faible={cats['Faible']}"
          f"  Mauvais={cats['Mauvais']}  [dégradés: {n_bad}]")

# ═══════════════════════════════════════════════════════════════════════════════
# FIGURES
# ═══════════════════════════════════════════════════════════════════════════════

# ── Figure 1 : Métriques comparatives (R2, RMSE, MAE) ────────────────────────
fig1, axes1 = plt.subplots(1, 3, figsize=(15, 6))
fig1.patch.set_facecolor('#F0F4FF')
fig1.suptitle("Comparaison des Modèles - XGBoost | Random Forest | MLP\n"
              "Station Sidi Khelifa | Base originale | Test 30%",
              fontsize=13, fontweight='bold', color=C1)

metriques = [('R2',       'R2',   False, 'Plus élevé = meilleur'),
             ('RMSE (mg/L)', 'RMSE', True,  'Plus bas = meilleur'),
             ('MAE (mg/L)',  'MAE',  True,  'Plus bas = meilleur')]

for ax, (titre_m, cle, lower_better, note) in zip(axes1, metriques):
    ax.set_facecolor('#F8FAFF')
    vals = [resultats[n][cle] for n in NOM_MODELES]
    bars = ax.bar(NOM_MODELES, vals, color=COLS_MOD, width=0.55,
                  edgecolor='white', linewidth=1.5)

    # Valeur au-dessus de chaque barre
    for bar, v in zip(bars, vals):
        ax.text(bar.get_x() + bar.get_width()/2,
                bar.get_height() + max(vals)*0.015,
                f'{v:.4f}', ha='center', va='bottom',
                fontsize=11, fontweight='bold', color=C1)

    # Couronne meilleur
    best_idx = vals.index(min(vals) if lower_better else max(vals))
    bars[best_idx].set_edgecolor(C4)
    bars[best_idx].set_linewidth(2.5)
    ax.text(best_idx, max(vals)*0.08, '*', ha='center',
            fontsize=14, color='white', fontweight='bold')

    ax.set_title(f"{titre_m}\n{note}", fontsize=11, fontweight='bold', color=C1)
    ax.spines[['top','right']].set_visible(False)
    ax.tick_params(colors=C2, labelsize=10)
    ax.grid(axis='y', alpha=0.25, color=C2)
    margin = max(vals) * 0.18
    ax.set_ylim(0, max(vals) + margin)
    ax.set_xticklabels(NOM_MODELES, rotation=0, fontsize=10, color=CT)

plt.tight_layout(rect=[0, 0, 1, 0.91])
chemin_f1 = os.path.join(DOSSIER, 'comparaison_metriques.png')
plt.savefig(chemin_f1, dpi=150, bbox_inches='tight', facecolor='#F0F4FF')
plt.close()
# Figures

# ── Figure 2 : Scatter réel vs prédit pour chaque modèle ─────────────────────
fig2, axes2 = plt.subplots(1, 3, figsize=(16, 5.5))
fig2.patch.set_facecolor('#F0F4FF')
fig2.suptitle("Réel vs Prédit - Comparaison des 3 Modèles\nStation Sidi Khelifa | Base originale",
              fontsize=13, fontweight='bold', color=C1)

mn = y_test.min(); mx = y_test.max()
for ax, nom, col in zip(axes2, NOM_MODELES, COLS_MOD):
    ax.set_facecolor('#F8FAFF')
    yp = y_preds[nom]
    r2_v = resultats[nom]['R2']
    rmse_v = resultats[nom]['RMSE']

    # Colorier par erreur absolue
    err_abs = np.abs(y_test - yp)
    sc = ax.scatter(y_test, yp, c=err_abs, cmap='YlOrRd',
                    s=45, alpha=0.70, edgecolors='white', linewidths=0.4,
                    vmin=0, vmax=err_abs.max())
    ax.plot([mn, mx], [mn, mx], '--', color=C2, lw=1.5, alpha=0.7)

    # Bandes ±1 mg/L et ±2 mg/L
    x_range = np.linspace(mn, mx, 100)
    ax.fill_between(x_range, x_range-1, x_range+1,
                    alpha=0.08, color=C_RF, label='±1 mg/L')
    ax.fill_between(x_range, x_range-2, x_range+2,
                    alpha=0.05, color=C_MLP, label='±2 mg/L')

    plt.colorbar(sc, ax=ax, label='|Erreur| (mg/L)',
                 fraction=0.04, pad=0.02)

    ax.set_xlabel("AL2SO4 Réel (mg/L)", fontsize=10, color=C1)
    ax.set_ylabel("AL2SO4 Prédit (mg/L)", fontsize=10, color=C1)
    ax.set_title(f"{nom}\nR2={r2_v:.4f}  |  RMSE={rmse_v:.4f} mg/L",
                 fontsize=11, fontweight='bold', color=col)
    ax.spines[['top','right']].set_visible(False)
    ax.tick_params(colors=C2, labelsize=9)
    ax.grid(alpha=0.15, color=C2)
    ax.legend(fontsize=8, framealpha=0.7, loc='upper left')

plt.tight_layout(rect=[0, 0, 1, 0.91])
chemin_f2 = os.path.join(DOSSIER, 'comparaison_scatter.png')
plt.savefig(chemin_f2, dpi=150, bbox_inches='tight', facecolor='#F0F4FF')
plt.close()
print(f"[OK] Figure 2 : {chemin_f2}")

# ── Figure 3 : Distribution des erreurs par modèle ───────────────────────────
fig3, axes3 = plt.subplots(1, 2, figsize=(14, 6))
fig3.patch.set_facecolor('#F0F4FF')
fig3.suptitle("Distribution des Erreurs par Modèle\nStation Sidi Khelifa | Test 30%",
              fontsize=13, fontweight='bold', color=C1)

# Histogramme des |erreurs|
ax = axes3[0]
ax.set_facecolor('#F8FAFF')
for nom, col in zip(NOM_MODELES, COLS_MOD):
    err = np.abs(y_test - y_preds[nom])
    ax.hist(err, bins=25, color=col, alpha=0.6, edgecolor='white',
            linewidth=0.7, label=f'{nom} (MAE={resultats[nom]["MAE"]:.3f})')
ax.axvline(1.0, color=CT, linestyle=':', lw=1.2, alpha=0.6, label='|err|=1 mg/L')
ax.axvline(2.0, color=C4, linestyle='--', lw=1.5, alpha=0.7, label='|err|=2 mg/L')
ax.axvline(3.0, color=CE, linestyle='--', lw=1.5, alpha=0.7, label='|err|=3 mg/L')
ax.set_xlabel("|Erreur absolue| (mg/L)", fontsize=11, color=C1)
ax.set_ylabel("Nombre d'échantillons", fontsize=11, color=C1)
ax.set_title("Distribution des Erreurs Absolues", fontsize=12, fontweight='bold', color=C1)
ax.legend(fontsize=9.5, framealpha=0.9)
ax.spines[['top','right']].set_visible(False)
ax.tick_params(colors=C2)
ax.grid(axis='y', alpha=0.2, color=C2)
# Barres empilées des catégories

# Barres empilées des catégories
ax = axes3[1]
ax.set_facecolor('#F8FAFF')
cat_names   = ['Excellent\n≤0.5', 'Bon\n≤1.0', 'Acceptable\n≤2.0',
               'Faible\n≤3.0', 'Mauvais\n>3.0']
cat_colors2 = ['#27AE60', '#52BE80', C3, C4, CE]
x = np.arange(len(NOM_MODELES))
bw = 0.14
cat_keys = ['Excellent','Bon','Acceptable','Faible','Mauvais']
bottoms = np.zeros(len(NOM_MODELES))
for cat, col_c in zip(cat_keys, cat_colors2):
    heights = [cats_all[n][cat]/len(y_test)*100 for n in NOM_MODELES]
    ax.bar(x, heights, bottom=bottoms, color=col_c, width=0.5,
           label=cat, edgecolor='white', linewidth=0.8)
    for i, (h, b) in enumerate(zip(heights, bottoms)):
        if h > 3.5:
            ax.text(i, b + h/2, f'{h:.0f}%', ha='center', va='center',
                    fontsize=9, color='white', fontweight='bold')
    bottoms += np.array(heights)
ax.set_xticks(x)
ax.set_xticklabels(NOM_MODELES, fontsize=10, color=CT)
ax.set_ylabel("Part (%)", fontsize=11, color=C1)
ax.set_title("Répartition des Catégories d'Erreur", fontsize=12, fontweight='bold', color=C1)
ax.legend(fontsize=8.5, framealpha=0.9, loc='lower right',
          ncol=2, bbox_to_anchor=(1.0, 0.0))
ax.spines[['top','right']].set_visible(False)
ax.tick_params(colors=C2)
ax.set_ylim(0, 110)

plt.tight_layout(rect=[0, 0, 1, 0.91])
chemin_f3 = os.path.join(DOSSIER, 'comparaison_distribution.png')
plt.savefig(chemin_f3, dpi=150, bbox_inches='tight', facecolor='#F0F4FF')
plt.close()
print(f"[OK] Figure 3 : {chemin_f3}")

# ── Figure 4 : Comparaison par saison ────────────────────────────────────────
fig4, axes4 = plt.subplots(1, 3, figsize=(16, 6))
fig4.patch.set_facecolor('#F0F4FF')
fig4.suptitle("Performance par Saison - Comparaison des 3 Modèles\nStation Sidi Khelifa | Base originale",
              fontsize=13, fontweight='bold', color=C1)

saisons_disp = [s for s in SAISONS_ORDRE if (s_test == s).sum() > 0]
palette_s = [C1, '#27AE60', C4, C2]

for ax, (titre_m2, cle2, lower_better2) in zip(
    axes4,
    [('R2', 'R2', False), ('RMSE (mg/L)', 'RMSE', True), ('MAE (mg/L)', 'MAE', True)]
):
    ax.set_facecolor('#F8FAFF')
    x = np.arange(len(saisons_disp))
    bw2 = 0.25

    for i, (nom, col) in enumerate(zip(NOM_MODELES, COLS_MOD)):
        rows_n = [r for r in rows_saison if r['Modele'] == nom]
        vals2  = [next((r[cle2] for r in rows_n if r['Saison']==s), 0) for s in saisons_disp]
        ax.bar(x + (i - 1)*bw2, vals2, width=bw2, label=nom,
               color=col, alpha=0.85, edgecolor='white', linewidth=0.8)
        for j, v in enumerate(vals2):
            ax.text(x[j] + (i-1)*bw2, v + max(vals2)*0.01,
                    f'{v:.3f}', ha='center', va='bottom', fontsize=7.5,
                    color=C1, fontweight='bold', rotation=70)

    ax.set_xticks(x)
    ax.set_xticklabels(saisons_disp, fontsize=10, color=CT)
    ax.set_title(titre_m2, fontsize=12, fontweight='bold', color=C1)
    ax.set_ylabel(titre_m2, fontsize=10, color=C1)
    ax.spines[['top','right']].set_visible(False)
    ax.tick_params(colors=C2)
    ax.grid(axis='y', alpha=0.2, color=C2)
    ax.legend(fontsize=8.5, framealpha=0.9)

plt.tight_layout(rect=[0, 0, 1, 0.91])
chemin_f4 = os.path.join(DOSSIER, 'comparaison_saison.png')
plt.savefig(chemin_f4, dpi=150, bbox_inches='tight', facecolor='#F0F4FF')
plt.close()
print(f"[OK] Figure 4 : {chemin_f4}")

# ── Figure 5 : Radar chart synthèse ──────────────────────────────────────────
fig5 = plt.figure(figsize=(8, 7))
fig5.patch.set_facecolor('#F0F4FF')
ax5 = fig5.add_subplot(111, polar=True)

# Normaliser les métriques [0,1] - R2 plus élevé = mieux, RMSE/MAE plus bas = mieux
r2_vals   = [resultats[n]['R2']   for n in NOM_MODELES]
rmse_vals = [resultats[n]['RMSE'] for n in NOM_MODELES]
mae_vals  = [resultats[n]['MAE']  for n in NOM_MODELES]
temps_vals= [resultats[n]['Temps']for n in NOM_MODELES]

def norm_score(vals, higher_better=True):
    mn_v, mx_v = min(vals), max(vals)
    if mx_v == mn_v: return [0.5]*len(vals)
    scores = [(v - mn_v)/(mx_v - mn_v) for v in vals]
    return scores if higher_better else [1.0 - s for s in scores]

categories = ['R2', 'RMSE\n(inverse)', 'MAE\n(inverse)', 'Vitesse\n(inverse)', 'Stabilité']
N_cat = len(categories)

# Calculer scores normalisés (0=pire, 1=meilleur)
scores_all = {}
for i, nom in enumerate(NOM_MODELES):
    r2_s    = norm_score(r2_vals,    True)[i]
    rmse_s  = norm_score(rmse_vals,  False)[i]
    mae_s   = norm_score(mae_vals,   False)[i]
    temps_s = norm_score(temps_vals, False)[i]
    # Stabilité = proportion de prédictions Excellent+Bon
    n_ok   = cats_all[nom]['Excellent'] + cats_all[nom]['Bon']
    stab_s = n_ok / len(y_test)
    stab_norm = norm_score([cats_all[n]['Excellent']+cats_all[n]['Bon']
                            for n in NOM_MODELES], True)[i]
    scores_all[nom] = [r2_s, rmse_s, mae_s, temps_s, stab_norm]

angles = np.linspace(0, 2*np.pi, N_cat, endpoint=False).tolist()
angles += angles[:1]

ax5.set_facecolor('#F8FAFF')
for nom, col in zip(NOM_MODELES, COLS_MOD):
    vals_r = scores_all[nom] + scores_all[nom][:1]
    ax5.plot(angles, vals_r, 'o-', color=col, linewidth=2, markersize=5, label=nom)
    ax5.fill(angles, vals_r, alpha=0.12, color=col)

ax5.set_xticks(angles[:-1])
ax5.set_xticklabels(categories, fontsize=10, color=CT)
ax5.set_ylim(0, 1)
ax5.set_yticks([0.25, 0.5, 0.75, 1.0])
ax5.set_yticklabels(['0.25','0.50','0.75','1.00'], fontsize=7, color=CM)
ax5.grid(color=CB, alpha=0.7)
ax5.spines['polar'].set_color(CB)

ax5.set_title("Synthèse des Performances - Radar\n(Score normalisé : 1 = meilleur)",
              fontsize=12, fontweight='bold', color=C1, pad=18)
ax5.legend(fontsize=10, framealpha=0.9, loc='lower right',
           bbox_to_anchor=(1.3, -0.1))
plt.tight_layout()
chemin_f5 = os.path.join(DOSSIER, 'comparaison_radar.png')
plt.savefig(chemin_f5, dpi=150, bbox_inches='tight', facecolor='#F0F4FF')
plt.close()
print(f"[OK] Figure 5 : {chemin_f5}")

# ── Sauvegarde Excel ──────────────────────────────────────────────────────────
chemin_xl = os.path.join(DOSSIER, 'comparaison_modeles.xlsx')
rows_global = [
    {'Modele': n, 'R2': resultats[n]['R2'], 'RMSE': resultats[n]['RMSE'],
     'MAE': resultats[n]['MAE'], 'Temps_s': resultats[n]['Temps']}
    for n in NOM_MODELES
]
# Prédictions test set
df_pred = pd.DataFrame({
    'AL2SO4_Reel'     : np.round(y_test, 4),
    'Saison'          : s_test,
    'Predit_XGBoost'  : np.round(y_preds['XGBoost'], 4),
    'Predit_RF'       : np.round(y_preds['Random Forest'], 4),
    'Predit_MLP'      : np.round(y_preds['MLP'], 4),
    'Err_XGBoost'     : np.round(np.abs(y_test - y_preds['XGBoost']), 4),
    'Err_RF'          : np.round(np.abs(y_test - y_preds['Random Forest']), 4),
    'Err_MLP'         : np.round(np.abs(y_test - y_preds['MLP']), 4),
})

with pd.ExcelWriter(chemin_xl, engine='openpyxl') as w:
    pd.DataFrame(rows_global).to_excel(w, sheet_name='Metriques_Global', index=False)
    pd.DataFrame(rows_saison).to_excel(w, sheet_name='Metriques_Saison', index=False)
    df_pred.to_excel(w, sheet_name='Predictions_Test', index=False)
    for nom in NOM_MODELES:
        cats = cats_all[nom]
        rows_c = [{'Categorie':k,'N':v,'Pct':round(v/len(y_test)*100,1)}
                  for k,v in cats.items()]
        pd.DataFrame(rows_c).to_excel(
            w, sheet_name=f'Cat_{nom[:3]}', index=False)
print(f"[OK] Excel : {chemin_xl}")

# ── CONCLUSIONS ───────────────────────────────────────────────────────────────
print(f"\n{'='*72}")
print(" CONCLUSIONS")
print(f"{'='*72}")

best = ordre[0]
worst = ordre[-1]
second = ordre[1]

print(f"""
  1. CLASSEMENT GLOBAL
     1er : {ordre[0]:<18} R2={resultats[ordre[0]]['R2']:.4f}  RMSE={resultats[ordre[0]]['RMSE']:.4f}  MAE={resultats[ordre[0]]['MAE']:.4f}
     2e  : {ordre[1]:<18} R2={resultats[ordre[1]]['R2']:.4f}  RMSE={resultats[ordre[1]]['RMSE']:.4f}  MAE={resultats[ordre[1]]['MAE']:.4f}
     3e  : {ordre[2]:<18} R2={resultats[ordre[2]]['R2']:.4f}  RMSE={resultats[ordre[2]]['RMSE']:.4f}  MAE={resultats[ordre[2]]['MAE']:.4f}

  2. ANALYSE COMPARATIVE
     -> {best} obtient le meilleur R2 ({resultats[best]['R2']:.4f}), indiquant qu'il
       explique mieux la variance de la dose AL2(SO4)3.
     -> Son RMSE ({resultats[best]['RMSE']:.4f} mg/L) et MAE ({resultats[best]['MAE']:.4f} mg/L) sont
       inférieurs, ce qui signifie des prédictions plus précises en valeur absolue.
     -> Le MLP nécessite un pré-traitement (normalisation StandardScaler) et
       une optimisation des hyperparamètres plus poussée. Il peut être amélioré
       avec plus de données ou un réseau plus profond.
     -> Random Forest est robuste, peu sensible aux hyperparamètres, mais moins
       précis sur les valeurs extrêmes (pics de turbidité, crues).

  3. CATÉGORIES D'ERREUR""")
for nom in NOM_MODELES:
    cats = cats_all[nom]
    n_ok  = cats['Excellent'] + cats['Bon']
    n_bad = cats['Faible'] + cats['Mauvais']
    print(f"     {nom:<18} : {n_ok/len(y_test)*100:.0f}% Excellent+Bon  |  "
          f"{n_bad/len(y_test)*100:.0f}% dégradés (Faible+Mauvais)")

print(f"""
  4. RECOMMANDATION
     Pour une application de contrôle en temps réel de la dose coagulante,
     {best} est recommandé grâce à sa combinaison de précision, robustesse
     et faible nombre de prédictions dégradées.
     L'ajout du filtrage par ondelettes (db4) sur les données d'entrée améliore
     encore les résultats, comme démontré dans les scripts précédents.
""")
print("="*72)
print("[DONE] Comparaison terminée. Résultats dans : resultats_modele/")
print("="*72)
