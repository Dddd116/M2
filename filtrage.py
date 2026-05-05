# =============================================================================
# FILTRAGE PAR ONDELETTES - STATION DE TRAITEMENT DES EAUX DE SIDI KHELIFA
# Base de données : SIDI_KHELIFA_DATA-2018-2019.xlsx
# Auteur : Script généré pour le traitement des paramètres physico-chimiques
# Objectif : Réduire le bruit dans les signaux temporels avant Machine Learning
# =============================================================================

# ==============================================================
# ÉTAPE 1 : IMPORTATION DES BIBLIOTHÈQUES NÉCESSAIRES
# ==============================================================
import pandas as pd                    # Manipulation de données tabulaires
import numpy as np                     # Calculs numériques
import pywt                            # Transformée en ondelettes (PyWavelets)
import matplotlib.pyplot as plt        # Visualisation des graphiques
import matplotlib
matplotlib.use('Agg')                  # Mode sans interface graphique (serveur)
import os                              # Gestion des fichiers et dossiers
from openpyxl import load_workbook     # Lecture/écriture de fichiers Excel
import warnings
warnings.filterwarnings('ignore')

# ==============================================================
# ÉTAPE 2 : CONFIGURATION GÉNÉRALE
# ==============================================================

# Chemin du fichier source (modifier si nécessaire)
FICHIER_SOURCE = "SIDI KHELIFA DATA-2018-2019.xlsx"

# Dossier de sortie pour les graphiques
DOSSIER_RESULTATS = "resultats_filtrage"

# Fichier Excel filtré de sortie
FICHIER_SORTIE = "SIDI KHELIFA DATA_FILTREE.xlsx"

# Fichier rapport texte
FICHIER_RAPPORT = "rapport_filtrage.txt"

# Paramètres du filtrage par ondelettes
ONDELETTE    = 'db4'    # Ondelette de Daubechies d'ordre 4
NIVEAU       = 3        # Niveau de décomposition
TYPE_SEUIL   = 'soft'   # Seuillage doux (soft thresholding)

# Variables d'entrée à filtrer (paramètres physico-chimiques)
VARIABLES_ENTREE = ['TUR', 'TE', 'pH', 'SC', 'DO']

# Variable cible à NE PAS filtrer (dose réelle à prédire)
VARIABLE_CIBLE = 'AL2SO4'

# Noms complets des variables pour les graphiques
NOMS_VARIABLES = {
    'TUR'  : 'Turbidité (NTU)',
    'TE'   : 'Température (°C)',
    'pH'   : 'Potentiel Hydrogène (pH)',
    'SC'   : 'Conductivité Électrique (µS/cm)',
    'DO'   : 'Oxygène Dissous (mg/L)',
}

print("=" * 65)
print("  FILTRAGE PAR ONDELETTES - STATION DE SIDI KHELIFA")
print("=" * 65)

# ==============================================================
# ÉTAPE 3 : CRÉATION DU DOSSIER DE RÉSULTATS
# ==============================================================
os.makedirs(DOSSIER_RESULTATS, exist_ok=True)
print(f"\n[✓] Dossier de résultats créé/vérifié : '{DOSSIER_RESULTATS}'")

# ==============================================================
# ÉTAPE 4 : CHARGEMENT DE LA BASE DE DONNÉES EXCEL
# ==============================================================
print(f"\n[→] Chargement du fichier : {FICHIER_SOURCE}")

try:
    # Lecture du fichier Excel avec pandas (ordre chronologique préservé)
    df = pd.read_excel(FICHIER_SOURCE, engine='openpyxl')
    print(f"[✓] Fichier chargé avec succès.")
    print(f"    - Nombre de lignes    : {df.shape[0]}")
    print(f"    - Nombre de colonnes  : {df.shape[1]}")
    print(f"    - Colonnes détectées  : {list(df.columns)}")
except FileNotFoundError:
    print(f"[✗] ERREUR : Le fichier '{FICHIER_SOURCE}' est introuvable.")
    print("     Vérifiez que le fichier est dans le même dossier que ce script.")
    exit(1)
except Exception as e:
    print(f"[✗] ERREUR lors de la lecture du fichier : {e}")
    exit(1)

# ==============================================================
# ÉTAPE 5 : VÉRIFICATION DES COLONNES REQUISES
# ==============================================================
print("\n[→] Vérification des colonnes requises...")

TOUTES_COLONNES = VARIABLES_ENTREE + [VARIABLE_CIBLE]
colonnes_manquantes = [col for col in TOUTES_COLONNES if col not in df.columns]

if colonnes_manquantes:
    print(f"[✗] ERREUR : Colonnes manquantes dans le fichier : {colonnes_manquantes}")
    print(f"     Colonnes disponibles : {list(df.columns)}")
    exit(1)
else:
    print(f"[✓] Toutes les colonnes requises sont présentes.")
    for col in TOUTES_COLONNES:
        print(f"     - {col}")

# ==============================================================
# ÉTAPE 6 : NETTOYAGE DES DONNÉES
# ==============================================================
print("\n[→] Nettoyage des données...")

# --- 6a. Affichage des valeurs manquantes AVANT nettoyage ---
print("\n  Valeurs manquantes AVANT nettoyage :")
valeurs_manquantes_avant = df[TOUTES_COLONNES].isnull().sum()
for col, count in valeurs_manquantes_avant.items():
    statut = "⚠ " if count > 0 else "✓ "
    print(f"     {statut}{col} : {count} valeur(s) manquante(s)")

total_manquant = valeurs_manquantes_avant.sum()
print(f"  → Total valeurs manquantes : {total_manquant}")

# --- 6b. Conversion des colonnes numériques en float ---
# On force la conversion et on remplace les valeurs non-numériques par NaN
print("\n  Conversion des colonnes en float...")
for col in TOUTES_COLONNES:
    df[col] = pd.to_numeric(df[col], errors='coerce')

# --- 6c. Interpolation linéaire des valeurs manquantes ---
# L'interpolation préserve la continuité du signal temporel
# (meilleure que la suppression de lignes pour les séries temporelles)
if total_manquant > 0:
    print(f"  Interpolation linéaire pour {total_manquant} valeur(s) manquante(s)...")
    df[TOUTES_COLONNES] = df[TOUTES_COLONNES].interpolate(
        method='linear',
        limit_direction='both'   # Interpole dans les deux directions
    )
    # Si des NaN persistent en début/fin de série (bfill/ffill)
    df[TOUTES_COLONNES] = df[TOUTES_COLONNES].fillna(method='bfill').fillna(method='ffill')

# --- 6d. Affichage des valeurs manquantes APRÈS nettoyage ---
print("\n  Valeurs manquantes APRÈS nettoyage :")
valeurs_manquantes_apres = df[TOUTES_COLONNES].isnull().sum()
for col, count in valeurs_manquantes_apres.items():
    statut = "✓" if count == 0 else "⚠"
    print(f"     {statut} {col} : {count} valeur(s) manquante(s)")

print(f"\n[✓] Nettoyage terminé. Nombre d'échantillons final : {len(df)}")

# Affichage des statistiques descriptives
print("\n  Statistiques descriptives des variables :")
print(df[TOUTES_COLONNES].describe().round(3).to_string())

# ==============================================================
# ÉTAPE 7 : FONCTION DE FILTRAGE PAR ONDELETTES
# ==============================================================

def wavelet_denoising(signal, wavelet='db4', level=3):
    """
    Filtre un signal 1D par seuillage d'ondelettes (wavelet thresholding).

    Algorithme :
    1. Décompose le signal avec la transformée en ondelettes discrète (DWT)
    2. Estime le bruit à partir du niveau le plus fin des coefficients de détail
    3. Calcule le seuil universel (Donoho & Johnstone, 1994)
    4. Applique un seuillage doux (soft) sur tous les coefficients de détail
    5. Reconstruit le signal filtré avec la DWT inverse (IDWT)

    Paramètres
    ----------
    signal   : array-like  →  Signal d'entrée 1D (série temporelle)
    wavelet  : str         →  Nom de l'ondelette (ex: 'db4', 'haar', 'sym8')
    level    : int         →  Niveau de décomposition de la DWT

    Retourne
    --------
    signal_filtre : np.ndarray  →  Signal filtré de même longueur que l'entrée
    """

    signal = np.array(signal, dtype=float)
    n = len(signal)  # Longueur originale du signal

    # --- Décomposition en ondelettes ---
    # pywt.wavedec retourne une liste : [cA_n, cD_n, cD_{n-1}, ..., cD_1]
    # cA_n  : coefficients d'approximation au niveau n
    # cD_k  : coefficients de détail au niveau k
    coefficients = pywt.wavedec(signal, wavelet=wavelet, level=level, mode='symmetric')

    # --- Estimation du bruit (sigma) ---
    # On utilise la médiane des coefficients de détail du niveau le plus fin (cD_1)
    # C'est la méthode robuste de Donoho & Johnstone (MAD - Median Absolute Deviation)
    # sigma = median(|cD_1|) / 0.6745
    coefficients_detail_fin = coefficients[-1]  # cD_1 : niveau de détail le plus fin
    sigma = np.median(np.abs(coefficients_detail_fin)) / 0.6745

    # --- Calcul du seuil universel (Universal Threshold) ---
    # Formule : lambda = sigma * sqrt(2 * ln(N))
    # N = nombre de coefficients du niveau le plus fin
    N = len(coefficients_detail_fin)
    if N == 0 or sigma == 0:
        return signal  # Évite la division par zéro ou signal nul

    seuil = sigma * np.sqrt(2 * np.log(N))

    # --- Application du seuillage doux (soft thresholding) ---
    # Pour chaque coefficient c : si |c| <= seuil → 0
    #                              sinon → sign(c) * (|c| - seuil)
    # On ne seuille PAS les coefficients d'approximation (coefficients[0])
    coefficients_seuilies = [coefficients[0]]  # Approximation inchangée
    for cD in coefficients[1:]:               # Détails de chaque niveau
        cD_seuillie = pywt.threshold(cD, value=seuil, mode='soft')
        coefficients_seuilies.append(cD_seuillie)

    # --- Reconstruction du signal filtré ---
    # pywt.waverec applique la DWT inverse (IDWT)
    signal_filtre = pywt.waverec(coefficients_seuilies, wavelet=wavelet, mode='symmetric')

    # --- Ajustement de la longueur ---
    # La reconstruction peut produire un signal légèrement plus long
    # On le tronque (ou complète) pour conserver exactement la même taille
    if len(signal_filtre) > n:
        signal_filtre = signal_filtre[:n]
    elif len(signal_filtre) < n:
        signal_filtre = np.pad(signal_filtre, (0, n - len(signal_filtre)), mode='edge')

    return signal_filtre


print("\n[✓] Fonction wavelet_denoising() définie.")

# ==============================================================
# ÉTAPE 8 : APPLICATION DU FILTRAGE AUX VARIABLES D'ENTRÉE
# ==============================================================
print("\n[→] Application du filtrage par ondelettes...")
print(f"    Ondelette : {ONDELETTE} | Niveau : {NIVEAU} | Seuillage : {TYPE_SEUIL}")
print(f"    Méthode de bruit : Médiane des coefficients de détail")
print(f"    Seuil : Universel (Donoho & Johnstone)")
print()

# Dictionnaire pour stocker les statistiques de filtrage
stats_filtrage = {}

for variable in VARIABLES_ENTREE:

    signal_original = df[variable].values  # Signal brut (numpy array)

    # Application du filtrage par ondelettes
    signal_filtre = wavelet_denoising(
        signal   = signal_original,
        wavelet  = ONDELETTE,
        level    = NIVEAU
    )

    # Ajout de la colonne filtrée dans le DataFrame
    nom_colonne_filtree = f"{variable}_filtre"
    df[nom_colonne_filtree] = signal_filtre

    # Calcul des métriques de comparaison
    rmse = np.sqrt(np.mean((signal_original - signal_filtre) ** 2))
    snr  = 10 * np.log10(np.var(signal_original) / np.var(signal_original - signal_filtre)) \
           if np.var(signal_original - signal_filtre) > 0 else float('inf')

    stats_filtrage[variable] = {'RMSE': rmse, 'SNR_dB': snr}

    print(f"  [✓] {variable:5s} → {nom_colonne_filtree:15s} | "
          f"RMSE={rmse:.4f} | SNR={snr:.2f} dB")

print(f"\n[✓] Filtrage appliqué sur {len(VARIABLES_ENTREE)} variable(s).")
print(f"[✓] Variable cible '{VARIABLE_CIBLE}' NON filtrée (conservée brute).")

# ==============================================================
# ÉTAPE 9 : CONSTRUCTION DE LA BASE DE DONNÉES FINALE
# ==============================================================
print("\n[→] Construction de la base de données filtrée...")

# Ordre des colonnes de sortie :
# TUR, TUR_filtre, TE, TE_filtre, pH, pH_filtre, SC, SC_filtre, DO, DO_filtre, AL2SO4
colonnes_ordre = []
for var in VARIABLES_ENTREE:
    colonnes_ordre.append(var)
    colonnes_ordre.append(f"{var}_filtre")
colonnes_ordre.append(VARIABLE_CIBLE)

# On garde aussi toutes les autres colonnes originales (dates, etc.)
autres_colonnes = [c for c in df.columns if c not in colonnes_ordre]
colonnes_finales = autres_colonnes + colonnes_ordre

# Création du DataFrame final
df_final = df[colonnes_finales].copy()

print(f"[✓] Base de données filtrée construite.")
print(f"    - Lignes   : {df_final.shape[0]}")
print(f"    - Colonnes : {df_final.shape[1]}")

# Aperçu des colonnes filtrées
print("\n  Aperçu des premières lignes (colonnes filtrées) :")
print(df_final[colonnes_ordre].head(5).round(4).to_string())

# ==============================================================
# ÉTAPE 10 : GÉNÉRATION DES GRAPHIQUES DE COMPARAISON
# ==============================================================
print(f"\n[→] Génération des graphiques de comparaison...")

COULEUR_ORIGINAL = '#E74C3C'   # Rouge pour le signal original
COULEUR_FILTRE   = '#2980B9'   # Bleu pour le signal filtré

for variable in VARIABLES_ENTREE:

    signal_original = df[variable].values
    signal_filtre   = df[f"{variable}_filtre"].values
    n_points        = len(signal_original)
    temps           = np.arange(n_points)  # Axe temporel (index)

    # --- Création de la figure avec 2 sous-graphiques ---
    fig, axes = plt.subplots(2, 1, figsize=(14, 8), sharex=True)
    fig.suptitle(
        f"Filtrage par Ondelettes — {NOMS_VARIABLES[variable]}\n"
        f"Station de Sidi Khelifa | Ondelette : {ONDELETTE} | Niveau : {NIVEAU} | Seuillage : soft",
        fontsize=13, fontweight='bold', y=1.01
    )

    # --- Sous-graphique 1 : Superposition original vs filtré ---
    ax1 = axes[0]
    ax1.plot(temps, signal_original,
             color=COULEUR_ORIGINAL, linewidth=0.9, alpha=0.85,
             label='Signal Original (brut)', zorder=2)
    ax1.plot(temps, signal_filtre,
             color=COULEUR_FILTRE, linewidth=1.5, alpha=0.95,
             label=f'Signal Filtré (db4, N={NIVEAU})', zorder=3)
    ax1.set_title('Comparaison : Signal Original vs Signal Filtré', fontsize=11)
    ax1.set_ylabel(NOMS_VARIABLES[variable], fontsize=10)
    ax1.legend(loc='upper right', fontsize=9, framealpha=0.9)
    ax1.grid(True, linestyle='--', alpha=0.5)
    ax1.set_facecolor('#F8F9FA')

    # Annotation des statistiques
    rmse = stats_filtrage[variable]['RMSE']
    snr  = stats_filtrage[variable]['SNR_dB']
    ax1.annotate(
        f"RMSE = {rmse:.4f}   |   SNR = {snr:.2f} dB",
        xy=(0.01, 0.97), xycoords='axes fraction',
        fontsize=8.5, va='top', ha='left',
        bbox=dict(boxstyle='round,pad=0.3', facecolor='white', edgecolor='gray', alpha=0.8)
    )

    # --- Sous-graphique 2 : Bruit extrait (différence) ---
    ax2 = axes[1]
    bruit = signal_original - signal_filtre
    ax2.plot(temps, bruit,
             color='#7F8C8D', linewidth=0.7, alpha=0.8,
             label='Composante bruit extraite')
    ax2.axhline(y=0, color='black', linewidth=0.8, linestyle='-')
    ax2.fill_between(temps, bruit, 0,
                     where=bruit > 0, color='#E74C3C', alpha=0.25, label='Bruit positif')
    ax2.fill_between(temps, bruit, 0,
                     where=bruit < 0, color='#3498DB', alpha=0.25, label='Bruit négatif')
    ax2.set_title('Composante Bruit Extrait (Original − Filtré)', fontsize=11)
    ax2.set_xlabel('Index Temporel (échantillons)', fontsize=10)
    ax2.set_ylabel(f'Bruit [{NOMS_VARIABLES[variable].split("(")[1].replace(")", "")}]',
                   fontsize=10)
    ax2.legend(loc='upper right', fontsize=9, framealpha=0.9)
    ax2.grid(True, linestyle='--', alpha=0.5)
    ax2.set_facecolor('#F8F9FA')

    plt.tight_layout()

    # --- Sauvegarde du graphique ---
    nom_fichier_graph = os.path.join(DOSSIER_RESULTATS, f"filtrage_{variable}.png")
    plt.savefig(nom_fichier_graph, dpi=150, bbox_inches='tight',
                facecolor='white', edgecolor='none')
    plt.close()
    print(f"  [✓] Graphique sauvegardé : {nom_fichier_graph}")


# ==============================================================
# GRAPHIQUE RÉCAPITULATIF : TOUS LES PARAMÈTRES
# ==============================================================
print("\n[→] Génération du graphique récapitulatif global...")

fig, axes = plt.subplots(len(VARIABLES_ENTREE), 1,
                          figsize=(16, 4 * len(VARIABLES_ENTREE)),
                          sharex=True)
fig.suptitle(
    "Vue d'Ensemble — Filtrage par Ondelettes de tous les Paramètres\n"
    f"Station de Sidi Khelifa | {ONDELETTE} | Niveau {NIVEAU} | Soft thresholding",
    fontsize=14, fontweight='bold', y=1.005
)

for i, variable in enumerate(VARIABLES_ENTREE):
    ax = axes[i]
    signal_original = df[variable].values
    signal_filtre   = df[f"{variable}_filtre"].values
    temps           = np.arange(len(signal_original))

    ax.plot(temps, signal_original,
            color=COULEUR_ORIGINAL, linewidth=0.8, alpha=0.7, label='Original')
    ax.plot(temps, signal_filtre,
            color=COULEUR_FILTRE, linewidth=1.4, alpha=0.95, label='Filtré')
    ax.set_ylabel(NOMS_VARIABLES[variable], fontsize=9)
    ax.legend(loc='upper right', fontsize=8)
    ax.grid(True, linestyle='--', alpha=0.4)
    ax.set_facecolor('#FAFAFA')

    rmse = stats_filtrage[variable]['RMSE']
    ax.annotate(f"RMSE={rmse:.4f}", xy=(0.01, 0.93), xycoords='axes fraction',
                fontsize=8, va='top', color='#555555')

axes[-1].set_xlabel('Index Temporel (échantillons)', fontsize=10)
plt.tight_layout()

nom_graph_global = os.path.join(DOSSIER_RESULTATS, "filtrage_GLOBAL_tous_parametres.png")
plt.savefig(nom_graph_global, dpi=150, bbox_inches='tight',
            facecolor='white', edgecolor='none')
plt.close()
print(f"  [✓] Graphique global sauvegardé : {nom_graph_global}")

# ==============================================================
# ÉTAPE 11 : SAUVEGARDE DE LA BASE FILTRÉE EN EXCEL
# ==============================================================
print(f"\n[→] Sauvegarde de la base de données filtrée...")

df_final.to_excel(FICHIER_SORTIE, index=False, engine='openpyxl')
print(f"[✓] Fichier Excel sauvegardé : {FICHIER_SORTIE}")

# Mise en forme légère avec openpyxl (couleurs d'en-tête)
wb = load_workbook(FICHIER_SORTIE)
ws = wb.active

from openpyxl.styles import PatternFill, Font, Alignment, Border, Side

# Couleurs pour les en-têtes
FILL_ORIGINAL = PatternFill("solid", fgColor="2C3E50")  # Gris foncé  → colonnes originales
FILL_FILTRE   = PatternFill("solid", fgColor="1A5276")  # Bleu foncé  → colonnes filtrées
FILL_CIBLE    = PatternFill("solid", fgColor="117A65")  # Vert foncé  → variable cible
FONT_HEADER   = Font(bold=True, color="FFFFFF", size=10, name="Arial")
ALIGN_CENTER  = Alignment(horizontal="center", vertical="center", wrap_text=True)

thin_border = Border(
    left=Side(style='thin'), right=Side(style='thin'),
    top=Side(style='thin'), bottom=Side(style='thin')
)

# Application du style sur la première ligne (en-têtes)
for cell in ws[1]:
    col_name = cell.value
    if col_name == VARIABLE_CIBLE:
        cell.fill = FILL_CIBLE
    elif col_name and col_name.endswith('_filtre'):
        cell.fill = FILL_FILTRE
    else:
        cell.fill = FILL_ORIGINAL
    cell.font      = FONT_HEADER
    cell.alignment = ALIGN_CENTER
    cell.border    = thin_border

# Ajustement automatique de la largeur des colonnes
for col in ws.columns:
    longueur_max = max((len(str(cell.value)) for cell in col if cell.value), default=8)
    ws.column_dimensions[col[0].column_letter].width = min(longueur_max + 3, 20)

wb.save(FICHIER_SORTIE)
print(f"[✓] Mise en forme Excel appliquée.")

# ==============================================================
# ÉTAPE 12 : CRÉATION DU RAPPORT DE FILTRAGE (TXT)
# ==============================================================
print(f"\n[→] Création du rapport de filtrage...")

with open(FICHIER_RAPPORT, 'w', encoding='utf-8') as rapport:
    rapport.write("=" * 65 + "\n")
    rapport.write("   RAPPORT DE FILTRAGE PAR ONDELETTES\n")
    rapport.write("   Station de Traitement des Eaux - Sidi Khelifa\n")
    rapport.write("=" * 65 + "\n\n")

    rapport.write(f"  Base de données utilisée   : {FICHIER_SOURCE}\n")
    rapport.write(f"  Fichier filtré généré      : {FICHIER_SORTIE}\n")
    rapport.write(f"  Dossier des graphiques     : {DOSSIER_RESULTATS}/\n\n")

    rapport.write("-" * 65 + "\n")
    rapport.write("  INFORMATIONS SUR LES DONNÉES\n")
    rapport.write("-" * 65 + "\n")
    rapport.write(f"  Nombre total d'échantillons : {len(df_final)}\n")
    rapport.write(f"  Nombre de colonnes finales  : {df_final.shape[1]}\n\n")

    rapport.write("-" * 65 + "\n")
    rapport.write("  MÉTHODE DE FILTRAGE\n")
    rapport.write("-" * 65 + "\n")
    rapport.write(f"  Méthode utilisée          : Transformée en Ondelettes Discrète (DWT)\n")
    rapport.write(f"  Bibliothèque              : PyWavelets (pywt)\n")
    rapport.write(f"  Ondelette utilisée        : {ONDELETTE} (Daubechies ordre 4)\n")
    rapport.write(f"  Niveau de décomposition   : {NIVEAU}\n")
    rapport.write(f"  Type de seuillage         : {TYPE_SEUIL.upper()} (seuillage doux)\n")
    rapport.write(f"  Estimation du bruit       : Médiane des coefficients de détail (MAD)\n")
    rapport.write(f"  Formule du seuil          : sigma * sqrt(2 * ln(N)) [Donoho & Johnstone]\n")
    rapport.write(f"  Mode de reconstruction    : symmetric\n\n")

    rapport.write("-" * 65 + "\n")
    rapport.write("  VARIABLES FILTRÉES (entrées pour le Machine Learning)\n")
    rapport.write("-" * 65 + "\n")
    for var in VARIABLES_ENTREE:
        rmse = stats_filtrage[var]['RMSE']
        snr  = stats_filtrage[var]['SNR_dB']
        rapport.write(f"  {var:5s} → {var}_filtre  |  {NOMS_VARIABLES[var]}\n")
        rapport.write(f"          RMSE = {rmse:.6f}  |  SNR = {snr:.2f} dB\n")
    rapport.write("\n")

    rapport.write("-" * 65 + "\n")
    rapport.write("  VARIABLE CIBLE (non filtrée)\n")
    rapport.write("-" * 65 + "\n")
    rapport.write(f"  {VARIABLE_CIBLE} : Dose de Sulfate d'Aluminium (mg/L)\n")
    rapport.write(f"  REMARQUE IMPORTANTE : La variable cible '{VARIABLE_CIBLE}'\n")
    rapport.write(f"  n'a PAS été filtrée car elle représente la dose réelle à\n")
    rapport.write(f"  prédire par les modèles de Machine Learning. Le filtrage\n")
    rapport.write(f"  de la variable cible introduirait un biais dans la prédiction.\n\n")

    rapport.write("-" * 65 + "\n")
    rapport.write("  UTILISATION POUR LE MACHINE LEARNING\n")
    rapport.write("-" * 65 + "\n")
    rapport.write("  Variables d'entrée (X) :\n")
    for var in VARIABLES_ENTREE:
        rapport.write(f"    → {var}_filtre\n")
    rapport.write(f"\n  Variable de sortie (y) :\n")
    rapport.write(f"    → {VARIABLE_CIBLE}\n\n")

    rapport.write("  Exemple de code pour charger les données filtrées :\n")
    rapport.write("  " + "-" * 55 + "\n")
    rapport.write(f"  import pandas as pd\n")
    rapport.write(f"  df = pd.read_excel('{FICHIER_SORTIE}')\n")
    rapport.write(f"  X = df[['TUR_filtre', 'TE_filtre', 'pH_filtre',\n")
    rapport.write(f"           'SC_filtre', 'DO_filtre']]\n")
    rapport.write(f"  y = df['AL2SO4']\n")
    rapport.write("  " + "-" * 55 + "\n\n")

    rapport.write("=" * 65 + "\n")
    rapport.write("  Filtrage terminé avec succès.\n")
    rapport.write("=" * 65 + "\n")

print(f"[✓] Rapport sauvegardé : {FICHIER_RAPPORT}")

# ==============================================================
# ÉTAPE 13 : AFFICHAGE DU RÉSUMÉ FINAL
# ==============================================================
print("\n" + "=" * 65)
print("  ✓  FILTRAGE TERMINÉ AVEC SUCCÈS")
print("=" * 65)
print(f"\n  Fichier Excel filtré  : {os.path.abspath(FICHIER_SORTIE)}")
print(f"  Dossier graphiques    : {os.path.abspath(DOSSIER_RESULTATS)}/")
print(f"  Rapport de filtrage   : {os.path.abspath(FICHIER_RAPPORT)}")
print()
print("  Résumé des fichiers générés :")
print(f"    → {FICHIER_SORTIE}")
print(f"    → {FICHIER_RAPPORT}")
for var in VARIABLES_ENTREE:
    print(f"    → {DOSSIER_RESULTATS}/filtrage_{var}.png")
print(f"    → {DOSSIER_RESULTATS}/filtrage_GLOBAL_tous_parametres.png")
print()
print("  Variables d'entrée pour les modèles ML :")
for var in VARIABLES_ENTREE:
    print(f"    X : {var}_filtre")
print(f"    y : {VARIABLE_CIBLE}  (non filtrée — valeur réelle)")
print()
print("  Paramètres de filtrage :")
print(f"    Ondelette : {ONDELETTE}   Niveau : {NIVEAU}   Seuillage : soft")
print(f"    Méthode bruit : Médiane MAD   Seuil : Universel")
print("=" * 65)