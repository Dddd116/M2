# =============================================================================
# ANALYSE DES PICS ET MINIMUMS — Dose Coagulant AL2SO4
# Le modèle peut-il prédire les valeurs extrêmes ?
# Ajustement saisonnier Hiver / Été — Hausse et Baisse
# 5 variables — Importance en % — Base filtrée
# Couleurs : #2B4DB0 | #6080C8 | #F5C98A | #E87830
# =============================================================================
import pandas as pd, numpy as np, os, warnings
warnings.filterwarnings('ignore')
import matplotlib.pyplot as plt
import matplotlib.gridspec as gridspec
from sklearn.model_selection import train_test_split
from sklearn.metrics import r2_score, mean_squared_error, mean_absolute_error
from sklearn.feature_selection import mutual_info_regression
import xgboost as xgb

FICHIER  = "SIDI KHELIFA DATA_FILTREE.xlsx"
CIBLE    = 'AL2SO4'
GRAINE   = 42
DOSSIER  = "resultats_modele"
os.makedirs(DOSSIER, exist_ok=True)

C1 = "#2B4DB0"; C2 = "#6080C8"; C3 = "#F5C98A"; C4 = "#E87830"
CR = "#C03020"; CV = "#2A7A3A"
SAISONS_ORDRE = ['Hiver', 'Printemps', 'Ete', 'Automne']

NOMS_AFFICHAGE = {
    'TUR_filtre': 'Turbidité',
    'TE_filtre' : 'Température',
    'pH_filtre' : 'pH',
    'SC_filtre' : 'Conductivité',
    'DO_filtre' : 'Oxygène dissous',
}

SEUIL_PIC = 90   # percentile → pics
SEUIL_MIN = 10   # percentile → minimums

print("="*65)
print(" ANALYSE PICS ET MINIMUMS — AL2SO4")
print(" Capacité d'ajustement du modèle XGBoost")
print("="*65)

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
print(f"\n  Echantillons : {len(df)}")

# ── Classification extrêmes ───────────────────────────────────────────────────
p_haut = np.percentile(df[CIBLE], SEUIL_PIC)
p_bas  = np.percentile(df[CIBLE], SEUIL_MIN)
df['type'] = 'Normal'
df.loc[df[CIBLE] >= p_haut, 'type'] = 'Pic'
df.loc[df[CIBLE] <= p_bas,  'type'] = 'Minimum'

n_pic = (df['type']=='Pic').sum()
n_min = (df['type']=='Minimum').sum()
print(f"\n  Seuil Pics    (P{SEUIL_PIC}) >= {p_haut:.2f} mg/L  →  {n_pic} points")
print(f"  Seuil Minimum (P{SEUIL_MIN}) <= {p_bas:.2f}  mg/L  →  {n_min} points")
print(f"  Normaux                        →  {(df['type']=='Normal').sum()} points")
print(f"  Plage AL2SO4 : [{df[CIBLE].min():.2f} , {df[CIBLE].max():.2f}]  "
      f"Moy={df[CIBLE].mean():.2f}  Std={df[CIBLE].std():.2f}")

# ── Entraînement ─────────────────────────────────────────────────────────────
X, y = df[FEATURES].values, df[CIBLE].values
saisons = df['saison'].values
types   = df['type'].values

(X_train, X_test, y_train, y_test,
 s_train, s_test, t_train, t_test) = train_test_split(
    X, y, saisons, types, test_size=0.30, random_state=GRAINE, stratify=saisons)

X_tr, X_val, y_tr, y_val = train_test_split(X_train, y_train, test_size=0.15, random_state=GRAINE)
PARAMS = dict(n_estimators=1000, max_depth=5, learning_rate=0.05,
              subsample=0.8, colsample_bytree=0.8, reg_alpha=0.1,
              reg_lambda=1.0, min_child_weight=3, gamma=0.1,
              random_state=GRAINE, n_jobs=-1)
modele = xgb.XGBRegressor(**PARAMS, early_stopping_rounds=50)
modele.fit(X_tr, y_tr, eval_set=[(X_tr,y_tr),(X_val,y_val)], verbose=False)
y_pred = modele.predict(X_test)

def met(yt, yp):
    if len(yt) == 0: return 0,0,0
    return (r2_score(yt,yp) if len(np.unique(yt))>1 else 1.0,
            float(np.sqrt(mean_squared_error(yt,yp))),
            float(mean_absolute_error(yt,yp)))

r2_g, rmse_g, mae_g = met(y_test, y_pred)
print(f"\n  METRIQUES GLOBALES — Test 30% ({len(y_test)} points) :")
print(f"    R²={r2_g:.4f}   RMSE={rmse_g:.4f} mg/L   MAE={mae_g:.4f} mg/L")

# ── Performance par type ──────────────────────────────────────────────────────
print(f"\n  CAPACITE DU MODELE SUR LES EXTREMES :")
print(f"  {'Type':<10} {'N':>4}  {'R²':>8}  {'RMSE':>8}  {'MAE':>8}  {'Biais':>8}  Explication")
print("  " + "-"*80)
rows_type = []
for t, couleur in [('Pic','rouge'), ('Normal','—'), ('Minimum','vert')]:
    mask = t_test == t
    if mask.sum() == 0: continue
    yt, yp = y_test[mask], y_pred[mask]
    r2t, rmset, maet = met(yt, yp)
    biais = float(np.mean(yp - yt))
    direction = ("Sous-estime" if biais < -0.5 else
                 "Surestime"   if biais > +0.5 else "Bon ajustement")
    print(f"  {t:<10} {mask.sum():>4}  {r2t:>8.4f}  {rmset:>8.4f}  {maet:>8.4f}  "
          f"{biais:>+8.4f}  {direction}")
    rows_type.append({'Type':t,'N':int(mask.sum()),'R2':round(r2t,4),
                      'RMSE':round(rmset,4),'MAE':round(maet,4),'Biais':round(biais,4),'Ajustement':direction})

# ── Analyse saisonnière Hiver et Été ─────────────────────────────────────────
print(f"\n  AJUSTEMENT SAISONNIER — HIVER et ETE :")
rows_saison = []
for s in ['Hiver', 'Ete']:
    mask_s = s_test == s
    if mask_s.sum() == 0: continue
    yt_s, yp_s = y_test[mask_s], y_pred[mask_s]
    tt_s = t_test[mask_s]
    print(f"\n  {s.upper()} (n={mask_s.sum()}) :")

    for t in ['Pic', 'Normal', 'Minimum']:
        mask_t = tt_s == t
        if mask_t.sum() == 0: continue
        yt, yp = yt_s[mask_t], yp_s[mask_t]
        r2t, rmset, maet = met(yt, yp)
        biais = float(np.mean(yp - yt))

        # Hausse vs Baisse (tendance par rapport à la moyenne)
        moy_s = df.loc[df['saison']==s, CIBLE].mean()
        cas_hausse = yt > moy_s
        cas_baisse = yt <= moy_s
        biais_hausse = float(np.mean(yp[cas_hausse] - yt[cas_hausse])) if cas_hausse.sum()>0 else 0
        biais_baisse = float(np.mean(yp[cas_baisse] - yt[cas_baisse])) if cas_baisse.sum()>0 else 0

        print(f"    {t:<10} n={mask_t.sum():>3}  R²={r2t:.4f}  RMSE={rmset:.4f}  "
              f"Biais={biais:+.4f}  "
              f"(hausse:{biais_hausse:+.3f} / baisse:{biais_baisse:+.3f})")
        rows_saison.append({'Saison':s,'Type':t,'N':int(mask_t.sum()),
                             'R2':round(r2t,4),'RMSE':round(rmset,4),'MAE':round(maet,4),
                             'Biais':round(biais,4),
                             'Biais_Hausse':round(biais_hausse,4),'Biais_Baisse':round(biais_baisse,4)})

# ── Importance features pour pics (MI) ───────────────────────────────────────
def agreger_pct(mi_dict_loc, vars_f, noms):
    res = {}
    for vf in vars_f:
        nom = noms.get(vf, vf)
        total = mi_dict_loc.get(vf, 0)
        for l in [1,2,3]:
            total += mi_dict_loc.get(f'{vf}_lag{l}', 0)
        res[nom] = total
    tot = sum(res.values())
    return dict(sorted({k: round(v/tot*100,1) for k,v in res.items()}.items(),
                        key=lambda x: x[1], reverse=True)) if tot > 0 else res

print(f"\n  IMPORTANCE DES FEATURES SUR LES PICS (MI) :")
mask_pics = t_test == 'Pic'
if mask_pics.sum() >= 5:
    mi_p = mutual_info_regression(X_test[mask_pics], y_test[mask_pics], random_state=GRAINE)
    pct_pics = agreger_pct(dict(zip(FEATURES, mi_p)), VARS_F, NOMS_AFFICHAGE)
    for rang, (f, p) in enumerate(pct_pics.items(), 1):
        print(f"    {rang}. {f:<22}  {p:.1f} %")

print(f"\n  IMPORTANCE DES FEATURES SUR LES MINIMUMS (MI) :")
mask_mins = t_test == 'Minimum'
if mask_mins.sum() >= 5:
    mi_m = mutual_info_regression(X_test[mask_mins], y_test[mask_mins], random_state=GRAINE)
    pct_mins = agreger_pct(dict(zip(FEATURES, mi_m)), VARS_F, NOMS_AFFICHAGE)
    for rang, (f, p) in enumerate(pct_mins.items(), 1):
        print(f"    {rang}. {f:<22}  {p:.1f} %")

# ── Sauvegarde Excel ──────────────────────────────────────────────────────────
chemin_xl = os.path.join(DOSSIER, 'analyse_pics_minimum.xlsx')
with pd.ExcelWriter(chemin_xl, engine='openpyxl') as w:
    pd.DataFrame(rows_type).to_excel(w, sheet_name='Performance_Par_Type', index=False)
    pd.DataFrame(rows_saison).to_excel(w, sheet_name='Ajustement_Saisonnier', index=False)
    if mask_pics.sum() >= 5:
        pd.DataFrame([{'Rang':i+1,'Feature':f,'Importance_pct':p}
                      for i,(f,p) in enumerate(pct_pics.items())]).to_excel(
            w, sheet_name='Importance_Pics', index=False)
    if mask_mins.sum() >= 5:
        pd.DataFrame([{'Rang':i+1,'Feature':f,'Importance_pct':p}
                      for i,(f,p) in enumerate(pct_mins.items())]).to_excel(
            w, sheet_name='Importance_Minimums', index=False)
print(f"\n[OK] Excel : {chemin_xl}")

# ── Figure 1 : Réel vs Prédit — Pics / Normal / Minimums ─────────────────────
fig1, axes1 = plt.subplots(1, 3, figsize=(16, 6))
fig1.patch.set_facecolor('#F0F4FF')
fig1.suptitle("Capacité du Modèle XGBoost sur les Valeurs Extrêmes\nStation Sidi Khelifa — Base Filtrée db4",
              fontsize=13, fontweight='bold', color=C1)

cfg = [('Pic', CR, '^'), ('Normal', C1, 'o'), ('Minimum', CV, 'v')]
for ax, (t, col, mk) in zip(axes1, cfg):
    ax.set_facecolor('#F8FAFF')
    mask = t_test == t
    if mask.sum() == 0:
        ax.set_visible(False)
        continue
    yt, yp = y_test[mask], y_pred[mask]
    r2t, rmset, maet = met(yt, yp)
    biais = float(np.mean(yp - yt))
    lmin  = min(yt.min(), yp.min()) - 1
    lmax  = max(yt.max(), yp.max()) + 1

    ax.scatter(yt, yp, color=col, alpha=0.65, s=50, marker=mk,
               edgecolors='white', linewidth=0.5, zorder=3)
    ax.plot([lmin,lmax], [lmin,lmax], '--', color='gray', lw=1.5, alpha=0.7, label='Parfaite')
    ax.set_xlim(lmin, lmax); ax.set_ylim(lmin, lmax)
    ax.set_xlabel("Réel (mg/L)", fontsize=10, color=C1)
    ax.set_ylabel("Prédit (mg/L)", fontsize=10, color=C1)
    ax.set_title(f"{t}  (n={mask.sum()})\nR²={r2t:.3f}  RMSE={rmset:.3f}",
                 fontsize=11, fontweight='bold', color=C1)
    ax.spines[['top','right']].set_visible(False)
    ax.tick_params(colors=C2)
    ax.grid(alpha=0.2, color=C2)
    direction = "Sous-estime" if biais < -0.5 else ("Surestime" if biais > 0.5 else "Ajuste")
    ax.text(0.04, 0.92, f"Biais={biais:+.3f}\n{direction}",
            transform=ax.transAxes, fontsize=9, color=C1,
            bbox=dict(facecolor=C3, alpha=0.8, boxstyle='round,pad=0.3'))

plt.tight_layout(rect=[0,0,1,0.92])
chemin_f1 = os.path.join(DOSSIER, 'pics_minimum_reel_predit.png')
plt.savefig(chemin_f1, dpi=150, bbox_inches='tight', facecolor='#F0F4FF')
plt.close()
print(f"[OK] Figure 1 : {chemin_f1}")

# ── Figure 2 : Hiver et Été — Hausse / Baisse ─────────────────────────────────
fig2, axes2 = plt.subplots(2, 2, figsize=(14, 10))
fig2.patch.set_facecolor('#F0F4FF')
fig2.suptitle("Ajustement Saisonnier du Modèle — Hiver & Été\nHausse vs Baisse de la Dose Coagulant",
              fontsize=13, fontweight='bold', color=C1)

palette_saison = {'Hiver': C1, 'Ete': C4}
axes_map = {'Hiver': (axes2[0,0], axes2[0,1]),
            'Ete':   (axes2[1,0], axes2[1,1])}

for s, (ax_up, ax_dn) in axes_map.items():
    mask_s = s_test == s
    if mask_s.sum() == 0:
        ax_up.set_visible(False); ax_dn.set_visible(False)
        continue
    yt_s, yp_s = y_test[mask_s], y_pred[mask_s]
    moy_s = df.loc[df['saison']==s, CIBLE].mean()
    col   = palette_saison[s]

    for ax, (label, cond) in zip([ax_up, ax_dn],
                                   [("Hausse (dose > moyenne)", yt_s > moy_s),
                                    ("Baisse  (dose <= moyenne)", yt_s <= moy_s)]):
        ax.set_facecolor('#F8FAFF')
        yt_c, yp_c = yt_s[cond], yp_s[cond]
        if len(yt_c) == 0:
            continue
        r2c, rmsc, maec = met(yt_c, yp_c)
        biais_c = float(np.mean(yp_c - yt_c))
        lmin = min(yt_c.min(), yp_c.min()) - 0.5
        lmax = max(yt_c.max(), yp_c.max()) + 0.5

        ax.scatter(yt_c, yp_c, color=col, alpha=0.65, s=45,
                   edgecolors='white', linewidth=0.5)
        ax.plot([lmin,lmax],[lmin,lmax],'--',color='gray',lw=1.5,alpha=0.7)
        ax.set_xlim(lmin,lmax); ax.set_ylim(lmin,lmax)
        ax.set_xlabel("Réel (mg/L)", fontsize=9.5, color=C1)
        ax.set_ylabel("Prédit (mg/L)", fontsize=9.5, color=C1)
        ax.set_title(f"{s} — {label}  (n={len(yt_c)})\nR²={r2c:.3f}  RMSE={rmsc:.3f}",
                     fontsize=10, fontweight='bold', color=C1)
        ax.spines[['top','right']].set_visible(False)
        ax.tick_params(colors=C2)
        ax.grid(alpha=0.2, color=C2)
        direction = "Sous-estime" if biais_c<-0.5 else ("Surestime" if biais_c>0.5 else "Ajuste")
        ax.text(0.04, 0.90, f"Biais={biais_c:+.3f}\n{direction}",
                transform=ax.transAxes, fontsize=9, color=C1,
                bbox=dict(facecolor=C3, alpha=0.8, boxstyle='round,pad=0.3'))

plt.tight_layout(rect=[0,0,1,0.93])
chemin_f2 = os.path.join(DOSSIER, 'pics_minimum_saisonnier.png')
plt.savefig(chemin_f2, dpi=150, bbox_inches='tight', facecolor='#F0F4FF')
plt.close()
print(f"[OK] Figure 2 : {chemin_f2}")

# ── Figure 3 : Importance % (Pics vs Minimums) ────────────────────────────────
if mask_pics.sum() >= 5 and mask_mins.sum() >= 5:
    fig3, axes3 = plt.subplots(1, 2, figsize=(12, 5))
    fig3.patch.set_facecolor('#F0F4FF')
    fig3.suptitle("Importance des Features — Pics vs Minimums (%)\nStation Sidi Khelifa (Mutual Information)",
                  fontsize=12, fontweight='bold', color=C1)

    for ax, (pct_d, titre, col) in zip(axes3,
        [(pct_pics, "Pics (P90+)", CR), (pct_mins, "Minimums (P10-)", CV)]):
        ax.set_facecolor('#F8FAFF')
        noms_f = list(pct_d.keys())
        vals_f = list(pct_d.values())
        cols_f = [C4 if i==0 else col for i in range(len(noms_f))]
        ax.barh(range(len(noms_f)), vals_f[::-1], color=cols_f[::-1],
                edgecolor='white', linewidth=1, height=0.55)
        ax.set_yticks(range(len(noms_f)))
        ax.set_yticklabels(noms_f[::-1], fontsize=11, color=C1, fontweight='bold')
        ax.set_xlabel("Importance (%)", fontsize=10, color=C1)
        ax.set_title(titre, fontsize=11, fontweight='bold', color=C1)
        ax.spines[['top','right']].set_visible(False)
        ax.set_xlim(0, max(vals_f)*1.25)
        for i, v in enumerate(vals_f[::-1]):
            ax.text(v + max(vals_f)*0.01, i, f'{v:.1f}%', va='center', fontsize=10, color=C1)
        ax.tick_params(colors=C2)
        ax.grid(axis='x', alpha=0.25, color=C2)

    plt.tight_layout(rect=[0,0,1,0.91])
    chemin_f3 = os.path.join(DOSSIER, 'pics_minimum_importance.png')
    plt.savefig(chemin_f3, dpi=150, bbox_inches='tight', facecolor='#F0F4FF')
    plt.close()
    print(f"[OK] Figure 3 : {chemin_f3}")

print(f"\n[DONE] Analyse Pics et Minimums terminee.")
print("="*65)
