# =============================================================================
# CLASSEMENT DES FEATURES — MUTUAL INFORMATION (sklearn)
# 5 variables : Turbidité, Température, pH, Conductivité, Oxygène dissous
# Base filtrée : SIDI KHELIFA DATA_FILTREE.xlsx
# Importance en % — pas de détail des lags
# Couleurs : #2B4DB0 | #6080C8 | #F5C98A | #E87830
# =============================================================================
import pandas as pd, numpy as np, os, warnings
warnings.filterwarnings('ignore')
import matplotlib.pyplot as plt
import matplotlib.patches as mpatches
from sklearn.feature_selection import mutual_info_regression
from sklearn.model_selection import train_test_split
import xgboost as xgb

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
print(" CLASSEMENT FEATURES — MUTUAL INFORMATION")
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

X = df[FEATURES].values
y = df[CIBLE].values

# ── Calcul Mutual Information (global) ───────────────────────────────────────
print("  Calcul Mutual Information (sklearn.feature_selection)...")
mi_scores = mutual_info_regression(X, y, random_state=GRAINE)
mi_dict   = dict(zip(FEATURES, mi_scores))

# ── Agrégation par variable de base (somme variable + lags) ──────────────────
def agreger(mi_dict, vars_f, noms):
    res = {}
    for vf in vars_f:
        nom = noms.get(vf, vf)
        total = mi_dict.get(vf, 0)
        for l in [1,2,3]:
            total += mi_dict.get(f'{vf}_lag{l}', 0)
        res[nom] = total
    total_all = sum(res.values())
    return {k: round(v/total_all*100, 2) for k, v in res.items()} if total_all > 0 else res

mi_pct_global = agreger(mi_dict, VARS_F, NOMS_AFFICHAGE)
mi_pct_global = dict(sorted(mi_pct_global.items(), key=lambda x: x[1], reverse=True))

print(f"\n  CLASSEMENT GLOBAL (Mutual Information) :")
print(f"  {'Rang':<5} {'Feature':<22} {'Importance':>12}")
print("  " + "-"*42)
for rang, (feat, pct) in enumerate(mi_pct_global.items(), 1):
    bar = '█' * int(pct / 2)
    print(f"  {rang:<5} {feat:<22} {pct:>10.1f} %  {bar}")

# ── MI par saison ─────────────────────────────────────────────────────────────
print(f"\n  CLASSEMENT PAR SAISON :")
mi_saison_pct = {}
for s in SAISONS_ORDRE:
    mask = df['saison'].values == s
    if mask.sum() < 5:
        continue
    mi_s = mutual_info_regression(X[mask], y[mask], random_state=GRAINE)
    mi_d = dict(zip(FEATURES, mi_s))
    pct_s = agreger(mi_d, VARS_F, NOMS_AFFICHAGE)
    pct_s = dict(sorted(pct_s.items(), key=lambda x: x[1], reverse=True))
    mi_saison_pct[s] = pct_s
    print(f"\n  {s} (n={mask.sum()}) :")
    for rang, (feat, pct) in enumerate(pct_s.items(), 1):
        print(f"    {rang}. {feat:<22} {pct:>6.1f} %")

# ── Sauvegarde Excel ──────────────────────────────────────────────────────────
chemin_xl = os.path.join(DOSSIER, 'mutual_info_classement.xlsx')
rows_global = [{'Rang': i+1, 'Feature': f, 'Importance (%)': p}
               for i, (f, p) in enumerate(mi_pct_global.items())]
with pd.ExcelWriter(chemin_xl, engine='openpyxl') as w:
    pd.DataFrame(rows_global).to_excel(w, sheet_name='Global', index=False)
    for s, pct_s in mi_saison_pct.items():
        rows_s = [{'Rang': i+1, 'Feature': f, 'Importance (%)': p}
                  for i, (f, p) in enumerate(pct_s.items())]
        pd.DataFrame(rows_s).to_excel(w, sheet_name=s, index=False)
print(f"\n[OK] Excel : {chemin_xl}")

# ── Figure : 2 graphiques (global + par saison) ───────────────────────────────
fig, axes = plt.subplots(1, 2, figsize=(14, 6))
fig.patch.set_facecolor('#F0F4FF')
fig.suptitle("Classement des Features — Mutual Information\nStation Sidi Khelifa (Base Filtrée db4)",
             fontsize=13, fontweight='bold', color=C1)

# --- Graphique global ---
ax1 = axes[0]
ax1.set_facecolor('#F8FAFF')
noms  = list(mi_pct_global.keys())
vals  = list(mi_pct_global.values())
cols  = [C4, C1, C1, C2, C2]  # 1er = orange, les autres bleu
bars  = ax1.barh(range(len(noms)), vals[::-1], color=cols[::-1],
                 edgecolor='white', linewidth=1, height=0.6)
ax1.set_yticks(range(len(noms)))
ax1.set_yticklabels(noms[::-1], fontsize=12, color=C1, fontweight='bold')
ax1.set_xlabel("Importance (%)", fontsize=11, color=C1)
ax1.set_title("Classement Global (5 Variables)", fontsize=12, fontweight='bold', color=C1)
ax1.spines[['top','right']].set_visible(False)
ax1.set_xlim(0, max(vals)*1.22)
for i, v in enumerate(vals[::-1]):
    ax1.text(v + max(vals)*0.01, i, f'{v:.1f}%', va='center',
             fontsize=11, color=C1, fontweight='bold')
ax1.tick_params(colors=C2)
ax1.grid(axis='x', alpha=0.25, color=C2)

# Médaille 1er
ax1.text(vals[-1]/2, len(noms)-1, '★ N°1', va='center', ha='center',
         fontsize=9, color='white', fontweight='bold')

# --- Graphique par saison ---
ax2 = axes[1]
ax2.set_facecolor('#F8FAFF')
if mi_saison_pct:
    saisons_disp = list(mi_saison_pct.keys())
    features_ord = list(mi_pct_global.keys())
    x = np.arange(len(features_ord))
    w = 0.18
    palette = [C1, C2, C3, C4]
    for i, s in enumerate(saisons_disp):
        h = [mi_saison_pct[s].get(f, 0) for f in features_ord]
        ax2.bar(x + i*w, h, width=w, label=s, color=palette[i], alpha=0.85,
                edgecolor='white', linewidth=0.7)
    ax2.set_xticks(x + w*1.5)
    ax2.set_xticklabels(features_ord, rotation=20, ha='right', fontsize=10, color=C1)
    ax2.set_ylabel("Importance (%)", fontsize=11, color=C1)
    ax2.set_title("Importance par Saison", fontsize=12, fontweight='bold', color=C1)
    ax2.spines[['top','right']].set_visible(False)
    ax2.legend(fontsize=9.5, framealpha=0.85)
    ax2.tick_params(colors=C2)
    ax2.grid(axis='y', alpha=0.25, color=C2)

plt.tight_layout(rect=[0,0,1,0.93])
chemin_png = os.path.join(DOSSIER, 'mutual_info_classement.png')
plt.savefig(chemin_png, dpi=150, bbox_inches='tight', facecolor='#F0F4FF')
plt.close()
print(f"[OK] Figure : {chemin_png}")

print(f"\n  TOP 5 FEATURES (Mutual Information) :")
for rang, (f, p) in enumerate(mi_pct_global.items(), 1):
    print(f"   {rang}. {f:<22}  {p:.1f} %")
print(f"\n[DONE]")
print("="*60)
