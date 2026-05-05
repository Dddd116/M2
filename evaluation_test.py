# =============================================================================
# EVALUATION SUR LES 30% TEST — AFFICHAGE COMPLET
# Valeur Réelle vs Valeur Prédite vs Erreur
# Station de Sidi Khelifa — Dose AL2SO4
# =============================================================================

import pandas as pd
import numpy as np
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
import matplotlib.gridspec as gridspec
import warnings
warnings.filterwarnings('ignore')
import os

from sklearn.model_selection import train_test_split
from sklearn.metrics import r2_score, mean_squared_error, mean_absolute_error
import xgboost as xgb
from openpyxl import load_workbook
from openpyxl.styles import PatternFill, Font, Alignment, Border, Side

# ==============================================================
# CONFIGURATION (identique à model.py pour reproductibilité)
# ==============================================================
FICHIER_FILTRE    = "SIDI KHELIFA DATA_FILTREE.xlsx"
DOSSIER_RESULTATS = "resultats_modele"
VARIABLES_ENTREE  = ['TUR_filtre', 'TE_filtre', 'pH_filtre', 'SC_filtre', 'DO_filtre']
VARIABLE_CIBLE    = 'AL2SO4'
GRAINE            = 42
SAISONS_ORDRE     = ['Hiver', 'Printemps', 'Ete', 'Automne']
COULEURS_SAISONS  = {'Hiver': '#3498DB', 'Printemps': '#2ECC71',
                     'Ete': '#E74C3C', 'Automne': '#E67E22'}

os.makedirs(DOSSIER_RESULTATS, exist_ok=True)

# ==============================================================
# ETAPE 1 : RECONSTRUCTION DU JEU DE DONNEES (identique model.py)
# ==============================================================
df = pd.read_excel(FICHIER_FILTRE, engine='openpyxl')

# Reconstruction de la date depuis DD / MM / YY
cols_lower = {c.lower(): c for c in df.columns}
df['Date'] = pd.to_datetime({
    'day':   df[cols_lower.get('dd', 'DD')],
    'month': df[cols_lower.get('mm', 'MM')],
    'year':  df[cols_lower.get('yy', 'YY')],
}, errors='coerce')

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
dates   = df['Date'].values

# ==============================================================
# ETAPE 2 : SPLIT 70/30 STRATIFIE (meme graine → meme partition)
# ==============================================================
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

# ==============================================================
# ETAPE 3 : ENTRAINEMENT XGBOOST (memes hyperparametres)
# ==============================================================
PARAMS = dict(n_estimators=1000, max_depth=5, learning_rate=0.05,
              subsample=0.80, colsample_bytree=0.80, reg_alpha=0.10,
              reg_lambda=1.00, min_child_weight=3, gamma=0.10,
              random_state=GRAINE, n_jobs=-1)

X_tr, X_val, y_tr, y_val = train_test_split(
    X_train, y_train, test_size=0.15, random_state=GRAINE)

modele = xgb.XGBRegressor(**PARAMS, early_stopping_rounds=50)
modele.fit(X_tr, y_tr, eval_set=[(X_tr, y_tr), (X_val, y_val)], verbose=False)

y_pred_test = modele.predict(X_test)

# ==============================================================
# ETAPE 4 : CONSTRUCTION DU TABLEAU DE RESULTATS
# ==============================================================
dates_test   = dates[idx_test]
erreur_abs   = np.abs(y_test - y_pred_test)
erreur_rel   = erreur_abs / (np.abs(y_test) + 1e-8) * 100
residu       = y_test - y_pred_test

df_resultats = pd.DataFrame({
    'N°'                 : np.arange(1, len(y_test) + 1),
    'Date'               : pd.to_datetime(dates_test).strftime('%d/%m/%Y'),
    'Saison'             : sai_test,
    'AL2SO4_Reel'        : np.round(y_test, 3),
    'AL2SO4_Predit'      : np.round(y_pred_test, 3),
    'Erreur'             : np.round(residu, 3),
    'Erreur_Abs'         : np.round(erreur_abs, 3),
    'Erreur_Rel_%'       : np.round(erreur_rel, 2),
})

# Trier par date pour la lisibilité
df_resultats = df_resultats.sort_values('Date').reset_index(drop=True)
df_resultats['N°'] = np.arange(1, len(df_resultats) + 1)

# ==============================================================
# ETAPE 5 : AFFICHAGE CONSOLE — TABLEAU COMPLET
# ==============================================================
print("=" * 90)
print("  EVALUATION SUR LES 30% TEST — VALEUR REELLE vs PREDITE vs ERREUR")
print("  Station de Sidi Khelifa | Modele XGBoost | AL2SO4 (mg/L)")
print("=" * 90)
print()

entete = (f"{'N°':>4}  {'Date':<12}  {'Saison':<10}  "
          f"{'Reel':>8}  {'Predit':>8}  {'Erreur':>8}  "
          f"{'|Erreur|':>8}  {'Err%':>7}  {'Qualite':<10}")
separateur = "-" * 90
print(entete)
print(separateur)

def qualite(err_abs):
    if err_abs <= 0.5:   return "Excellent"
    elif err_abs <= 1.0: return "Bon"
    elif err_abs <= 2.0: return "Acceptable"
    elif err_abs <= 3.0: return "Faible"
    else:                return "Mauvais"

for _, row in df_resultats.iterrows():
    q = qualite(row['Erreur_Abs'])
    print(f"{int(row['N°']):>4}  {row['Date']:<12}  {row['Saison']:<10}  "
          f"{row['AL2SO4_Reel']:>8.3f}  {row['AL2SO4_Predit']:>8.3f}  "
          f"{row['Erreur']:>+8.3f}  {row['Erreur_Abs']:>8.3f}  "
          f"{row['Erreur_Rel_%']:>6.2f}%  {q:<10}")

print(separateur)

# Ligne de résumé global
print(f"{'MOYENNE':>39}  {df_resultats['AL2SO4_Reel'].mean():>8.3f}  "
      f"{df_resultats['AL2SO4_Predit'].mean():>8.3f}  "
      f"{df_resultats['Erreur'].mean():>+8.3f}  "
      f"{df_resultats['Erreur_Abs'].mean():>8.3f}  "
      f"{df_resultats['Erreur_Rel_%'].mean():>6.2f}%")
print(f"{'ECART-TYPE':>39}  {df_resultats['AL2SO4_Reel'].std():>8.3f}  "
      f"{df_resultats['AL2SO4_Predit'].std():>8.3f}  "
      f"{'':>9}  "
      f"{df_resultats['Erreur_Abs'].std():>8.3f}  "
      f"{df_resultats['Erreur_Rel_%'].std():>6.2f}%")
print(f"{'MAX |ERREUR|':>39}  {'':>9}  {'':>9}  {'':>9}  "
      f"{df_resultats['Erreur_Abs'].max():>8.3f}  "
      f"{df_resultats['Erreur_Rel_%'].max():>6.2f}%")
print("=" * 90)

# ==============================================================
# ETAPE 6 : METRIQUES GLOBALES
# ==============================================================
r2   = r2_score(y_test, y_pred_test)
rmse = float(np.sqrt(mean_squared_error(y_test, y_pred_test)))
mae  = float(mean_absolute_error(y_test, y_pred_test))

print()
print("=" * 50)
print("  METRIQUES DE PERFORMANCE — ENSEMBLE TEST (30%)")
print("=" * 50)
print(f"  Nombre d'echantillons test : {len(y_test)}")
print(f"  R²  (coeff. determination) : {r2:.4f}")
print(f"  RMSE (racine MSE)          : {rmse:.4f} mg/L")
print(f"  MAE  (erreur abs. moyenne) : {mae:.4f} mg/L")
print()

# Distribution des niveaux de qualite
print("  Repartition par niveau d'erreur :")
seuils = [('Excellent  (|err| <= 0.5)', lambda e: e <= 0.5),
          ('Bon        (|err| <= 1.0)', lambda e: (e > 0.5) & (e <= 1.0)),
          ('Acceptable (|err| <= 2.0)', lambda e: (e > 1.0) & (e <= 2.0)),
          ('Faible     (|err| <= 3.0)', lambda e: (e > 2.0) & (e <= 3.0)),
          ('Mauvais    (|err|  > 3.0)', lambda e: e > 3.0)]
for label, cond in seuils:
    n   = int(cond(df_resultats['Erreur_Abs']).sum())
    pct = n / len(df_resultats) * 100
    barre = '|' * int(pct / 2)
    print(f"    {label} : {n:3d} ({pct:5.1f}%)  {barre}")

# ==============================================================
# ETAPE 7 : BILAN PAR SAISON
# ==============================================================
print()
print("=" * 60)
print("  BILAN PAR SAISON")
print("=" * 60)
print(f"  {'Saison':<12} {'N':>4}  {'R2':>7}  {'RMSE':>7}  {'MAE':>7}  {'Err%Moy':>8}")
print(f"  {'-'*58}")
for s in SAISONS_ORDRE:
    mask = df_resultats['Saison'] == s
    if mask.sum() == 0:
        continue
    y_r = df_resultats.loc[mask, 'AL2SO4_Reel'].values
    y_p = df_resultats.loc[mask, 'AL2SO4_Predit'].values
    r2_s   = r2_score(y_r, y_p)
    rmse_s = float(np.sqrt(mean_squared_error(y_r, y_p)))
    mae_s  = float(mean_absolute_error(y_r, y_p))
    err_s  = df_resultats.loc[mask, 'Erreur_Rel_%'].mean()
    print(f"  {s:<12} {mask.sum():>4}  {r2_s:>7.4f}  {rmse_s:>7.4f}  "
          f"{mae_s:>7.4f}  {err_s:>7.2f}%")
print("=" * 60)

# ==============================================================
# ETAPE 8 : SAUVEGARDE EXCEL FORMATE
# ==============================================================
chemin_excel = os.path.join(DOSSIER_RESULTATS, 'evaluation_30pct_test.xlsx')
df_resultats.to_excel(chemin_excel, index=False, engine='openpyxl')

wb = load_workbook(chemin_excel)
ws = wb.active

# Styles
FILL_HEADER  = PatternFill("solid", fgColor="1A3A5C")
FILL_ALT     = PatternFill("solid", fgColor="EBF5FB")
FILL_EXCEL   = PatternFill("solid", fgColor="D5E8D4")
FILL_BON     = PatternFill("solid", fgColor="FFF2CC")
FILL_ACCEPT  = PatternFill("solid", fgColor="FFE6CC")
FILL_MAUVAIS = PatternFill("solid", fgColor="F8CECC")

FONT_HEADER  = Font(bold=True, color="FFFFFF", size=10, name="Calibri")
FONT_DATA    = Font(size=9, name="Calibri")
FONT_BOLD    = Font(bold=True, size=9, name="Calibri")
ALIGN_CENTER = Alignment(horizontal="center", vertical="center")
ALIGN_RIGHT  = Alignment(horizontal="right",  vertical="center")
thin_border  = Border(
    left=Side(style='thin'), right=Side(style='thin'),
    top=Side(style='thin'),  bottom=Side(style='thin')
)

# En-têtes
for cell in ws[1]:
    cell.fill      = FILL_HEADER
    cell.font      = FONT_HEADER
    cell.alignment = ALIGN_CENTER
    cell.border    = thin_border

# Ajustement largeurs
col_widths = [5, 13, 11, 13, 13, 10, 10, 11]
for i, w in enumerate(col_widths, 1):
    ws.column_dimensions[ws.cell(1, i).column_letter].width = w

# Colorer les lignes selon l'erreur absolue
COL_ERR_ABS = 7   # colonne Erreur_Abs (1-based)
for row_idx, row in enumerate(ws.iter_rows(min_row=2), start=2):
    err_val = ws.cell(row_idx, COL_ERR_ABS).value
    if err_val is None:
        continue
    if err_val <= 0.5:
        fill = FILL_EXCEL    # vert
    elif err_val <= 1.0:
        fill = FILL_ALT      # bleu clair
    elif err_val <= 2.0:
        fill = FILL_BON      # jaune
    elif err_val <= 3.0:
        fill = FILL_ACCEPT   # orange
    else:
        fill = FILL_MAUVAIS  # rouge

    for cell in row:
        cell.fill      = fill
        cell.font      = FONT_DATA
        cell.alignment = ALIGN_CENTER
        cell.border    = thin_border

# Figer la première ligne
ws.freeze_panes = 'A2'
wb.save(chemin_excel)
print(f"\n[OK] Fichier Excel formate : {chemin_excel}")

# ==============================================================
# ETAPE 9 : VISUALISATIONS DETAILLEES
# ==============================================================
print("\n[->] Generation des graphiques...")

fig = plt.figure(figsize=(18, 14))
fig.suptitle(
    f"Evaluation Complète — 30% Test ({len(y_test)} échantillons)\n"
    f"Station de Sidi Khelifa | Modèle XGBoost | "
    f"R²={r2:.4f}  RMSE={rmse:.4f}  MAE={mae:.4f} mg/L",
    fontsize=14, fontweight='bold'
)
gs = gridspec.GridSpec(3, 2, figure=fig, hspace=0.42, wspace=0.30)

# ── Graphe 1 : Série chronologique Réel vs Prédit ───────────────
ax1 = fig.add_subplot(gs[0, :])
dates_tri = df_resultats['Date'].values
reel_tri  = df_resultats['AL2SO4_Reel'].values
pred_tri  = df_resultats['AL2SO4_Predit'].values
x_idx     = np.arange(len(dates_tri))

ax1.plot(x_idx, reel_tri, color='#2C3E50', linewidth=1.4,
         label='Valeur Réelle', zorder=3, alpha=0.9)
ax1.plot(x_idx, pred_tri, color='#E74C3C', linewidth=1.4,
         linestyle='--', label='Valeur Prédite (XGBoost)', zorder=4, alpha=0.9)
ax1.fill_between(x_idx, reel_tri, pred_tri, alpha=0.18,
                 color='#E74C3C', label='Écart')

# Marquer les saisons par fond coloré
saisons_dates = df_resultats['Saison'].values
for i in range(len(saisons_dates)):
    ax1.axvspan(i - 0.5, i + 0.5,
                color=COULEURS_SAISONS.get(saisons_dates[i], '#CCCCCC'),
                alpha=0.06, linewidth=0)

# Étiquettes de dates espacées
step = max(1, len(x_idx) // 15)
ax1.set_xticks(x_idx[::step])
ax1.set_xticklabels(dates_tri[::step], rotation=35, ha='right', fontsize=7)
ax1.set_ylabel('AL2SO4 (mg/L)', fontsize=10)
ax1.set_title('Série Chronologique : Valeur Réelle vs Valeur Prédite (Ensemble Test)',
              fontsize=11, fontweight='bold')
ax1.legend(fontsize=9, loc='upper right')
ax1.set_facecolor('#FAFAFA')
ax1.grid(True, linestyle='--', alpha=0.4)

# ── Graphe 2 : Scatter Réel vs Prédit par saison ────────────────
ax2 = fig.add_subplot(gs[1, 0])
for s in SAISONS_ORDRE:
    mask = df_resultats['Saison'] == s
    if mask.sum() == 0:
        continue
    ax2.scatter(df_resultats.loc[mask, 'AL2SO4_Reel'],
                df_resultats.loc[mask, 'AL2SO4_Predit'],
                color=COULEURS_SAISONS[s], s=28, alpha=0.7,
                label=f'{s} (n={mask.sum()})', edgecolors='none')
lim = [min(reel_tri.min(), pred_tri.min()) * 0.95,
       max(reel_tri.max(), pred_tri.max()) * 1.05]
ax2.plot(lim, lim, 'k--', linewidth=1.2, label='Idéal (y=x)')
ax2.set_xlim(lim); ax2.set_ylim(lim)
ax2.set_xlabel('AL2SO4 Réel (mg/L)', fontsize=10)
ax2.set_ylabel('AL2SO4 Prédit (mg/L)', fontsize=10)
ax2.set_title('Prédit vs Réel — par Saison', fontsize=10, fontweight='bold')
ax2.legend(fontsize=8, loc='upper left')
ax2.set_facecolor('#FAFAFA')
ax2.grid(True, linestyle='--', alpha=0.5)
ax2.annotate(f'R² = {r2:.4f}', xy=(0.97, 0.04), xycoords='axes fraction',
             ha='right', fontsize=9,
             bbox=dict(boxstyle='round', facecolor='white', alpha=0.85))

# ── Graphe 3 : Erreur absolue par échantillon ───────────────────
ax3 = fig.add_subplot(gs[1, 1])
couleurs_err = [COULEURS_SAISONS.get(s, '#888888')
                for s in df_resultats['Saison']]
bars = ax3.bar(x_idx, df_resultats['Erreur_Abs'].values,
               color=couleurs_err, alpha=0.8, width=0.8)
ax3.axhline(mae, color='#2C3E50', linestyle='--', linewidth=1.5,
            label=f'MAE = {mae:.3f} mg/L')
ax3.axhline(rmse, color='#8E44AD', linestyle=':', linewidth=1.5,
            label=f'RMSE = {rmse:.3f} mg/L')
ax3.set_xlabel('Échantillons Test (ordre chronologique)', fontsize=9)
ax3.set_ylabel('|Erreur| (mg/L)', fontsize=10)
ax3.set_title("Erreur Absolue par Échantillon", fontsize=10, fontweight='bold')
ax3.legend(fontsize=8)
ax3.set_facecolor('#FAFAFA')
ax3.grid(True, axis='y', linestyle='--', alpha=0.4)

# Legende saisons
from matplotlib.patches import Patch
legend_saisons = [Patch(color=COULEURS_SAISONS[s], label=s) for s in SAISONS_ORDRE]
ax3.legend(handles=legend_saisons + [
    plt.Line2D([0],[0], color='#2C3E50', lw=1.5, ls='--', label=f'MAE={mae:.3f}'),
    plt.Line2D([0],[0], color='#8E44AD', lw=1.5, ls=':', label=f'RMSE={rmse:.3f}'),
], fontsize=8, loc='upper right', ncol=2)

# ── Graphe 4 : Résidus (Réel − Prédit) ──────────────────────────
ax4 = fig.add_subplot(gs[2, 0])
residus = df_resultats['Erreur'].values
ax4.bar(x_idx, residus,
        color=['#2ECC71' if r >= 0 else '#E74C3C' for r in residus],
        alpha=0.75, width=0.8)
ax4.axhline(0, color='black', linewidth=1.2)
sigma = residus.std()
ax4.axhline(+2*sigma, color='#E74C3C', linewidth=1, linestyle=':',
            label=f'+2σ = +{2*sigma:.2f}')
ax4.axhline(-2*sigma, color='#E74C3C', linewidth=1, linestyle=':',
            label=f'-2σ = {-2*sigma:.2f}')
ax4.set_xlabel('Échantillons Test (ordre chronologique)', fontsize=9)
ax4.set_ylabel('Résidu = Réel − Prédit (mg/L)', fontsize=10)
ax4.set_title('Résidus par Échantillon (Vert=surprédit, Rouge=sous-prédit)',
              fontsize=10, fontweight='bold')
ax4.legend(fontsize=8)
ax4.set_facecolor('#FAFAFA')
ax4.grid(True, axis='y', linestyle='--', alpha=0.4)

# ── Graphe 5 : Boxplot erreur absolue par saison ────────────────
ax5 = fig.add_subplot(gs[2, 1])
donnees_bp = [df_resultats.loc[df_resultats['Saison'] == s, 'Erreur_Abs'].values
              for s in SAISONS_ORDRE if (df_resultats['Saison'] == s).sum() > 0]
saisons_pres = [s for s in SAISONS_ORDRE
                if (df_resultats['Saison'] == s).sum() > 0]
bp = ax5.boxplot(donnees_bp, labels=saisons_pres, patch_artist=True,
                 medianprops=dict(color='black', linewidth=2.5),
                 flierprops=dict(marker='o', markersize=4, alpha=0.5))
for patch, s in zip(bp['boxes'], saisons_pres):
    patch.set_facecolor(COULEURS_SAISONS[s])
    patch.set_alpha(0.8)
ax5.axhline(mae, color='#2C3E50', linestyle='--', linewidth=1.3,
            label=f'MAE globale = {mae:.3f}')
ax5.set_ylabel('|Erreur| (mg/L)', fontsize=10)
ax5.set_title('Distribution de l\'Erreur Absolue par Saison',
              fontsize=10, fontweight='bold')
ax5.legend(fontsize=8)
ax5.set_facecolor('#FAFAFA')
ax5.grid(True, axis='y', linestyle='--', alpha=0.4)

chemin_fig = os.path.join(DOSSIER_RESULTATS, 'evaluation_test_complet.png')
plt.savefig(chemin_fig, dpi=150, bbox_inches='tight', facecolor='white')
plt.close()
print(f"[OK] Graphique sauvegarde : {chemin_fig}")

# ==============================================================
# RESUME FINAL CONSOLE
# ==============================================================
print()
print("=" * 60)
print("  RESUME FINAL — EVALUATION 30% TEST")
print("=" * 60)
print(f"  Echantillons evalues    : {len(y_test)}")
print(f"  Plage reelle AL2SO4     : [{y_test.min():.2f}, {y_test.max():.2f}] mg/L")
print()
print(f"  R2  (coefficient)       : {r2:.4f}   ->  {r2*100:.1f}% de la variance expliquee")
print(f"  RMSE                    : {rmse:.4f} mg/L")
print(f"  MAE                     : {mae:.4f} mg/L")
print()
print(f"  Erreur relative moyenne : {df_resultats['Erreur_Rel_%'].mean():.2f}%")
print(f"  Erreur max              : {df_resultats['Erreur_Abs'].max():.3f} mg/L")
print(f"  Erreur min              : {df_resultats['Erreur_Abs'].min():.3f} mg/L")
print()
print(f"  Predictions excellentes (err<=0.5) : "
      f"{(df_resultats['Erreur_Abs']<=0.5).sum()}/{len(df_resultats)} "
      f"({(df_resultats['Erreur_Abs']<=0.5).mean()*100:.1f}%)")
print(f"  Predictions acceptables (err<=2.0) : "
      f"{(df_resultats['Erreur_Abs']<=2.0).sum()}/{len(df_resultats)} "
      f"({(df_resultats['Erreur_Abs']<=2.0).mean()*100:.1f}%)")
print()
print(f"  Fichiers generes :")
print(f"    -> {chemin_excel}")
print(f"    -> {chemin_fig}")
print("=" * 60)
