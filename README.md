# MLVOT — suivi multi-objets (IoU, Kalman, apparence)

## Installation avec uv

Depuis la racine du dépôt, avec [uv](https://docs.astral.sh/uv/) installé :

```bash
uv sync --locked
```

`uv` installe la version de Python indiquée dans `.python-version`, crée
l'environnement `.venv` et installe les dépendances fixées par `uv.lock`.
Les paramètres du tracker se passent en arguments de commande.

## Lancer le tracker

```bash
uv run main.py
```

Par défaut : détections `Yolov5l` (YOLO26x avec `--tracker appearance`, voir Partie IV),
export MOT dans `ADL-Rundle-6.txt`.
Le fichier `ADL-Rundle-6.txt` du dépôt est la sortie du meilleur tracker
(`uv run main.py --tracker appearance`, HOTA 49.34) ; toute autre commande sans `--out`
le remplace.
Le mode par défaut est IOU. Pour utiliser IOU avec la prédiction Kalman :

```bash
uv run main.py --tracker kalman
```

Les options `--show`, `--video`, `--out` et la source de détections sont
disponibles dans tous les modes (`--tracker iou`, `kalman` ou `appearance`).

Aucune activation manuelle de `.venv` n'est nécessaire.

Afficher les images (touche `q` pour quitter) et enregistrer la vidéo :

```bash
uv run main.py Yolov5l --show --video tracking.mp4
```

Autres sources de détections :

```bash
uv run main.py Yolov5s --out ADL-Rundle-6.txt
uv run main.py public-dataset --out ADL-Rundle-6.txt
```

`--show` nécessite une session graphique. L'export texte et `--video` peuvent
s'exécuter sans fenêtre. Les données sont lues dans `ADL-Rundle-6/` à côté du script.
Les dossiers parents des chemins `--out` et `--video` doivent déjà exister.

## Tracker avec apparence (Partie IV)

```bash
uv run main.py --tracker appearance                     # meilleur tracker : YOLO26x + ReID, HOTA 49.34
uv run main.py --tracker appearance --descriptor hist   # histogramme de couleurs (naïf)
uv run main.py --tracker appearance --descriptor cnn    # MobileNetV3 pré-entraîné
```

Les réglages par défaut de `--tracker appearance` sont ceux trouvés sur YOLO26x avec le
ReID (voir Partie IV) : sans source de détections, ce mode lit donc les détections
YOLO26x. Sur une autre source (`uv run main.py Yolov5l --tracker appearance`), ces
réglages ne sont pas les meilleurs (46.71 contre 47.11 sur Yolov5l). Les tableaux
histogramme / CNN / ReID sur Yolov5l utilisent les réglages trouvés sur Yolov5l,
appliqués par `tune_appearance.py`.

Les descripteurs des détections sont calculés une fois puis mis en cache dans
`results/features/`. Le mode `cnn` télécharge les poids de MobileNetV3 au premier
lancement et nécessite PyTorch (version CPU, déclarée dans `pyproject.toml`).

Détections d'un détecteur récent (YOLO26x, COCO, classe « person »), générées hors
ligne puis lues comme les autres (environ 10 min sur CPU, poids téléchargés au
premier lancement) :

```bash
uv run detect.py                                   # -> ADL-Rundle-6/det/yolo26x/det.txt (conf >= 0.7)
uv run main.py yolo26x --tracker kalman --out kalman_y26.txt
uv run main.py yolo26x --tracker appearance --out app_y26.txt      # = défaut de --tracker appearance
```

`--interpolate` remplit les frames où une track n'a pas été vue (post-traitement
hors ligne, les boîtes ajoutées ne sont pas dessinées dans la vidéo).

Vidéo de démonstration du meilleur tracker (boîtes observées colorées par identifiant,
prédiction de Kalman en rouge fin ; `*.mp4` n'est pas versionné) :

```bash
uv run main.py --tracker appearance --video demo_final.mp4 --out final.txt
```

## Évaluation (Partie III)

TrackEval n'est pas versionné ; le cloner à la racine du dépôt :

```bash
git clone https://github.com/JonathonLuiten/TrackEval.git
```

Chaque chiffre et chaque figure de ce README sort d'une de ces commandes (les tableaux
vont dans `results/`, les figures dans `figures/`) :

| Commande | Ce qu'elle produit | Partie |
|---|---|---|
| `taskset -c 0-3 uv run evaluate.py` | IoU, Kalman et tracker final sur les 4 détections : HOTA, IDF1, IDSW, FPS (~2 min) | III, IV |
| `uv run tune.py` | réglage de l'IoU et de Kalman (~5 min) | III |
| `uv run analysis.py part3` | changements d'identité classés par cause, figures A et B | III |
| `uv run analysis.py detections` | boîtes trouvées par chaque détecteur, personnes cachées, figure F | III, IV |
| `uv run tune_appearance.py hist`, `cnn`, `reid` | réglage de l'apparence sur Yolov5l, vérification sur les autres (~2 min chacun) | IV |
| `uv run analysis.py appearance` | changements d'identité avec l'apparence, figures C et D | IV |
| `uv run tune_detections.py` | seuil de confiance et hauteur minimale des boîtes YOLO26x | IV |
| `uv run tune_appearance.py yolo26x` | tous les trackers sur YOLO26x, avec et sans interpolation | IV |
| `uv run analysis.py interpolation` | les boîtes interpolées tombent-elles sur une personne ? | IV |
| `uv run tune_appearance.py grid` | grille de 216 réglages sur YOLO26x + ReID (~10 min) | IV |
| `uv run analysis.py final` | changements d'identité du tracker final, figures E | IV |

Les descripteurs d'apparence sont mis en cache dans `results/features/` ; sans cache, le
ReID prend environ 10 min par détecteur. `analysis.py` n'a pas besoin de TrackEval.
`taskset -c 0-3` garde le tracking sur les cœurs performants (voir « Mesure du FPS ») ;
sans lui, les scores sont les mêmes, seul le FPS change.

### Résultats

Séquence ADL-Rundle-6, mêmes détections pour les deux trackers. Réglages par
défaut : `IOU_THRESHOLD = 0.3`, `MAX_MISSED_FRAMES = 5`, `STD_ACC = 1`,
`STD_MEAS = 5`. Le FPS ne mesure que le tracking (sans lecture d'images ni
affichage), meilleur de 3 essais. Extrait du tableau de `evaluate.py` (voir le
bilan de la Partie IV pour le tableau complet).

| Détections | Tracker | HOTA | DetA | AssA | IDF1 | IDSW | FPS |
|---|---|---|---|---|---|---|---|
| Yolov5s | IoU | 39.83 | 44.87 | 36.28 | 49.58 | 64 | 17885 |
| Yolov5s | Kalman | 41.26 | 44.91 | 38.83 | 51.70 | 63 | 3931 |
| Yolov5l | IoU | 41.69 | 46.65 | 38.09 | 51.57 | 59 | 9488 |
| Yolov5l | Kalman | 42.72 | 47.08 | 39.56 | 52.91 | 52 | 2468 |
| public-dataset | IoU | 19.15 | 31.45 | 11.92 | 22.72 | 203 | 4366 |
| public-dataset | Kalman | 20.94 | 31.33 | 14.42 | 25.06 | 183 | 1541 |

DetA mesure la qualité de détection, AssA la qualité d'association des
identités. L'AssA est plus bas que la DetA partout (très net avec
public-dataset) : l'association est le point faible. Kalman n'agit que sur
l'AssA (la DetA ne bouge pas).

**Mesure du FPS.** Machine : Intel Core i7-1255U (portable, 2 cœurs performants et
8 cœurs économes, 12 threads), sur secteur, profil « performance ». Le tracking n'utilise
qu'un cœur ; il est fixé sur les cœurs performants (`taskset -c 0-3`). Sur un cœur
économe, Kalman tourne 2 fois moins vite (mesuré : environ 3000 contre 1400 FPS sur
Yolov5s), et la batterie, la chaleur ou un autre programme lancé en même temps changent
aussi le résultat. Même dans ces conditions, deux lancements diffèrent encore jusqu'à
25 % : seuls les ordres de grandeur comptent.

Kalman fait un peu mieux que l'IoU seul (+1 à +1.8 point de HOTA, moins de
changements d'identité), mais 3 à 4.5 fois plus lent (largement au-dessus du
temps réel). Les détections pèsent plus que le tracker : avec public-dataset,
le HOTA est deux fois plus bas.

**Réglage des hyperparamètres** (`tune.py`, grille réglée sur Yolov5l, puis
vérifiée sur les deux autres détections qui n'ont pas servi au choix) :

| Détections | Tracker | Paramètres | HOTA | IDF1 | IDSW |
|---|---|---|---|---|---|
| Yolov5l (réglage) | IoU | défaut | 41.69 | 51.57 | 59 |
| Yolov5l (réglage) | IoU | `iou>=0.5` | 41.81 | 51.41 | 63 |
| Yolov5l (réglage) | Kalman | défaut | 42.72 | 52.91 | 52 |
| Yolov5l (réglage) | Kalman | `iou>=0.2, max_missed=30, std_acc=0.5, std_meas=10` | 44.62 | 57.67 | 41 |
| Yolov5s (vérif.) | Kalman | défaut | 41.26 | 51.70 | 63 |
| Yolov5s (vérif.) | Kalman | réglé | 43.97 | 59.53 | 61 |
| public-dataset (vérif.) | Kalman | défaut | 20.94 | 25.06 | 183 |
| public-dataset (vérif.) | Kalman | réglé | 23.71 | 30.83 | 183 |

- IoU seul : le réglage n'apporte rien (écart de bruit, et moins bon sur les
  autres détections). Les valeurs par défaut sont conservées.
- Kalman : le gain se retrouve sur les détections de vérification. Il profite
  d'une mémoire plus longue (`max_missed` 20-30), ce que l'IoU seul ne fait pas.
- Les valeurs réglées de Kalman ne sont pas appliquées au mode `--tracker kalman`,
  qui garde les valeurs de la Partie II. Plusieurs optimums sont au bord de la grille (`max_missed=30`, `std_acc=0.5`,
  `std_meas=10`) : l'optimum réel peut être plus loin.

**Analyse des échecs** (détections Yolov5l, comparaison au gt) :

- **Détection** (`uv run analysis.py detections`) : seulement 71 % des boîtes du gt sont
  retrouvées par Yolov5l (IoU ≥ 0.5 ; 64 % pour Yolov5s, 56 % pour public-dataset).
  C'est la limite principale, la même pour les deux trackers.
- **Changements d'identité classés par cause** (`uv run analysis.py part3`). Chaque
  personne du gt est suivie avec la même règle d'association que TrackEval : les totaux
  sont exactement les IDSW du tableau. « Disparition » : pendant au moins une frame,
  aucune boîte du tracker ne couvrait la personne (IoU < 0.5), le plus souvent parce
  qu'elle était cachée derrière quelqu'un. « Échange » : sans disparition, le nouvel
  identifiant était juste avant sur une autre personne. « Rapide » : la personne se
  déplace de plus de 2.7 % de sa hauteur par frame, comme les 10 % de boîtes du gt les
  plus rapides (environ 8 px par frame pour une personne de 300 px).

  | Tracker | IDSW | Disparition 1-5 frames | 6-30 | 31-60 | > 60 | Échange | Autre | Rapide |
  |---|---|---|---|---|---|---|---|---|
  | IoU | 59 | 6 | 33 | 9 | 5 | 4 | 2 | 9 |
  | Kalman | 52 | 3 | 31 | 9 | 5 | 3 | 1 | 9 |

- **Disparition temporaire** : 80 % (IoU) et 87 % (Kalman) des changements arrivent
  après une disparition de plus de 5 frames (`MAX_MISSED_FRAMES`) : la track est déjà
  supprimée, aucun des deux trackers ne peut garder l'identité. Kalman gagne surtout
  sur les disparitions courtes (1-5 frames : 6 → 3), où la prédiction garde la track
  au bon endroit.
- **Chevauchement** : l'échange direct d'identifiants entre deux personnes visibles qui
  se croisent est rare (4 pour l'IoU, 3 pour Kalman). Le chevauchement agit surtout de
  façon indirecte : la personne de derrière est cachée, n'est plus détectée, et c'est
  la disparition qui casse l'identité. Kalman n'y change presque rien (31 changements
  au lieu de 33 après 6 à 30 frames cachées) : la prédiction ne sert à rien si la track
  est supprimée avant la réapparition.
- **Mouvement rapide** : 9 changements sur 59 (IoU) et 9 sur 52 (Kalman) arrivent sur
  une personne rapide, soit 15 à 17 % alors que 10 % des boîtes sont rapides. C'est un
  léger excès, sur trop peu de cas pour conclure ; ce n'est pas la cause principale.
  Kalman n'en évite aucun (9 → 9).
- Un seul run sur une seule séquence : des écarts de 1 à 2 points de HOTA ne sont
  pas forcément significatifs.

**Visualisations** (`uv run analysis.py part3`) : une ligne par tracker (IoU en haut,
Kalman en bas), recadrées autour de la personne suivie (contour blanc = vérité
terrain). Pour un changement après une disparition, les colonnes sont la dernière frame
avant le trou, le milieu du trou et la réapparition ; pour un échange, la frame d'avant,
la frame de l'échange et 15 frames après. Les exemples sont choisis par une règle fixe :
le trou le plus long quand un tracker réussit et l'autre échoue, le cas médian quand les
deux échouent.

- `figures/A_Yolov5l_kalman_keeps_gap10_f377.png` (Kalman aide) : une personne au
  second plan, en partie cachée derrière une femme qui porte un enfant, n'est plus
  couverte pendant 10 frames. L'IoU lui donne un nouvel identifiant (86 → 34), Kalman
  garde 33.
- `figures/B_Yolov5l_both_switch_gap14_f188.png` (Kalman ne suffit pas) : une femme
  cachée 14 frames derrière la dame en vert au premier plan. Les deux trackers lui
  donnent un nouvel identifiant (26 → 42).
- `figures/B_Yolov5l_both_swap_swap_f444.png` (chevauchement) : dans un groupe serré à
  l'entrée d'un magasin, les deux trackers mettent sur la personne l'identifiant d'une
  voisine à la frame 444 (IoU 56 → 95, Kalman 59 → 85).

### Partie IV : tracker avec apparence

**Idée** : les limites de la Partie III sont surtout des disparitions longues
(l'association, AssA, est le point faible). Le tracker Kalman est étendu ainsi :
la similarité devient `S = α·IoU + β·cos(apparence)` (formule du sujet), chaque
track garde un descripteur d'apparence (moyenne mobile), et les tracks perdues
sont conservées plus longtemps (30 frames) pour être ré-associées à leur
réapparition. Deux descripteurs, avec la même procédure : un histogramme de
couleurs HSV (haut et bas du corps, naïf) et MobileNetV3-small ImageNet (CNN).
Réglage sur Yolov5l uniquement (`tune_appearance.py`, 40 configurations :
β, seuil de S, mémoire), meilleure configuration identique pour les deux :
β = 0.5, seuil 0.4, mémoire 30. Les autres détections servent de vérification.

| Détections | Tracker | HOTA | DetA | AssA | IDF1 | IDSW |
|---|---|---|---|---|---|---|
| Yolov5l (réglage) | Kalman (Partie II, sujet) | 42.72 | 47.08 | 39.56 | 52.91 | 52 |
| Yolov5l (réglage) | Kalman réglé | 44.62 | 46.78 | 43.21 | 57.67 | 41 |
| Yolov5l (réglage) | Apparence, histogramme | 45.14 | 46.76 | 44.22 | 60.12 | 37 |
| Yolov5l (réglage) | Apparence, CNN | **46.05** | 46.66 | 46.02 | 61.14 | 28 |
| Yolov5s (vérif.) | Kalman (Partie II, sujet) | 41.26 | 44.91 | 38.83 | 51.70 | 63 |
| Yolov5s (vérif.) | Kalman réglé | 43.97 | 44.62 | 43.99 | 59.53 | 61 |
| Yolov5s (vérif.) | Apparence, histogramme | **44.36** | 44.58 | 44.92 | 61.04 | 39 |
| Yolov5s (vérif.) | Apparence, CNN | 42.05 | 43.88 | 41.18 | 54.89 | 37 |
| public-dataset (vérif.) | Kalman (Partie II, sujet) | 20.94 | 31.33 | 14.42 | 25.06 | 183 |
| public-dataset (vérif.) | Kalman réglé | 23.71 | 31.01 | 18.48 | 30.83 | 183 |
| public-dataset (vérif.) | Apparence, histogramme | **24.21** | 31.26 | 19.00 | 32.39 | 161 |
| public-dataset (vérif.) | Apparence, CNN | 22.81 | 30.58 | 17.25 | 28.78 | 181 |

**Lecture**

- Par rapport au Kalman du sujet, les deux versions gagnent sur le réglage
  (+2.4 et +3.3 points de HOTA avec Yolov5l), mais **la plus grande partie vient
  du réglage de Kalman lui-même** (mémoire plus longue, bruit). La contribution
  propre de l'apparence est la comparaison avec « Kalman réglé » : de +0.4 à +0.5
  point de HOTA avec l'histogramme, ce qui est petit.
- **Le descripteur CNN ne se généralise pas** : meilleur sur Yolov5l (où on a
  réglé), mais moins bon que Kalman réglé sur les deux autres détections
  (HOTA 42.05 contre 43.97, et 22.81 contre 23.71). L'histogramme, plus simple,
  est meilleur sur toutes les détections de vérification. Hypothèse non
  vérifiée : MobileNetV3 est entraîné sur ImageNet (classification d'objets),
  pas pour distinguer des personnes ; un modèle de ré-identification (OSNet)
  ferait probablement mieux, mais n'a pas été testé.
- **Les deux réduisent les changements d'identité** (IDSW) sur les trois
  détections, par exemple 61 → 39 (histogramme) et 61 → 37 (CNN) avec Yolov5s.
  Sur Yolov5l, classés par cause (`uv run analysis.py appearance`) :

  | Tracker | IDSW | Disparition 1-5 frames | 6-30 | 31-60 | > 60 | Échange | Autre | Rapide |
  |---|---|---|---|---|---|---|---|---|
  | Kalman (Partie II) | 52 | 3 | 31 | 9 | 5 | 3 | 1 | 9 |
  | Kalman réglé | 41 | 2 | 17 | 8 | 5 | 6 | 3 | 4 |
  | Apparence, histogramme | 37 | 2 | 17 | 6 | 5 | 6 | 1 | 6 |
  | Apparence, CNN | 28 | 2 | 9 | 6 | 4 | 6 | 1 | 3 |

  La plus grande partie du gain vient déjà de la mémoire de Kalman réglé (6-30 frames :
  31 → 17). L'histogramme n'ajoute presque rien (31-60 frames : 8 → 6) ; le CNN réduit
  encore les disparitions de 6 à 30 frames (17 → 9). Au-delà de 60 frames, rien ne
  change. Les échanges doublent (3 → 6) dès Kalman réglé, sans apparence : ils viennent
  du seuil d'IoU plus bas (0.2) et de la mémoire plus longue, pas de l'apparence.
- **Non résolu** : la détection (DetA reste autour de 47 avec YOLO et 31 avec
  public-dataset). Aucun de ces trackers n'améliore les personnes jamais détectées.
- **Vitesse** : le tracking seul (colonne FPS de `tune_appearance.py`) reste proche de
  Kalman réglé (environ 1500-1650 contre 1800-2000 FPS sur Yolov5l), mais le calcul des
  descripteurs est à part. Sans cache (fichier `results/features/<descripteur>_Yolov5l.npz`
  supprimé), `uv run main.py Yolov5l --tracker appearance --descriptor hist` (puis `cnn`)
  prend environ 8 s et 40 s pour 525 frames, chargement compris, soit environ 70 et 13
  images par seconde sur CPU. Le CNN est sous le temps réel (30 images par seconde).
- Un seul run, une seule séquence : les écarts de moins d'un point de HOTA ne sont
  pas forcément significatifs.

**Visualisations** (`uv run analysis.py appearance`, Yolov5l, même présentation qu'en
Partie III) : une ligne par tracker (Kalman Partie II, Kalman réglé, apparence
histogramme, apparence CNN).

- `figures/C_Yolov5l_appearance_keeps_gap37_f155.png` : une personne cachée 37 frames
  (117 à 155) derrière la dame en vert puis l'homme en bleu. Les deux Kalman lui donnent
  un nouvel identifiant (6 → 30 et 6 → 23), les deux trackers avec apparence gardent 6.
- `figures/D_Yolov5l_all_switch_gap34_f168.png` : une personne cachée 34 frames derrière
  l'homme en bleu. Les quatre trackers échouent, mais pas de la même façon : les deux
  Kalman perdent la track (23 → 33, 18 → 25) ; avec l'apparence, l'identifiant 6 part
  sur un homme en pantalon beige, presque à la même place que la personne à la frame
  133, et la personne reçoit un nouvel identifiant (23 et 22).

### Partie IV : meilleur détecteur et interpolation

**Détecteur YOLO26x** (`detect.py`, pré-entraîné COCO, images en 1280 px). Les
détections de confiance ≥ 0.05 sont dans `det/yolo26x_raw`
(`uv run detect.py --conf 0.05 --name yolo26x_raw`) ; `det/yolo26x` garde celles de
confiance ≥ 0.7. Ce seuil a été choisi sur cette séquence (`uv run tune_detections.py`,
HOTA) :

| Confiance min. | 0.1 | 0.2 | 0.3 | 0.4 | 0.5 | 0.6 | **0.7** | 0.8 | 0.9 |
|---|---|---|---|---|---|---|---|---|---|
| Détections | 7594 | 6800 | 6270 | 5764 | 5279 | 4783 | 4306 | 3772 | 1811 |
| Kalman (Partie II) | 37.26 | 38.31 | 39.59 | 40.73 | 41.92 | 43.15 | **44.21** | 43.99 | 26.31 |
| Kalman réglé | 38.88 | 41.26 | 42.90 | 44.12 | 44.80 | 45.25 | **46.77** | 46.42 | 28.47 |

Trackers sur YOLO26x (`uv run tune_appearance.py yolo26x` ; l'apparence garde les
réglages trouvés sur Yolov5l) :

| Détections | Tracker | HOTA | DetA | AssA | IDF1 | IDSW |
|---|---|---|---|---|---|---|
| Yolov5l | Kalman (Partie II) | 42.72 | 47.08 | 39.56 | 52.91 | 52 |
| Yolov5l | Kalman réglé | 44.62 | 46.78 | 43.21 | 57.67 | 41 |
| Yolov5l | Apparence CNN | 46.05 | 46.66 | 46.02 | 61.14 | 28 |
| YOLO26x | Kalman (Partie II) | 44.21 | 50.18 | 39.65 | 55.29 | 57 |
| YOLO26x | Kalman réglé | **46.77** | 50.19 | 44.08 | 62.54 | 38 |
| YOLO26x | Apparence histogramme | 46.52 | 49.65 | 44.10 | 62.03 | 39 |
| YOLO26x | Apparence CNN | 45.20 | 49.52 | 41.82 | 57.71 | 30 |

- Gain de +1.5 point de HOTA (Kalman Partie II) à +2.2 (Kalman réglé), venant du
  DetA (+3). Avec YOLO26x, l'apparence n'apporte plus rien par rapport à Kalman réglé.
- **Pourquoi le gain est faible** (`uv run analysis.py detections`) : YOLO26x trouve
  72.6 % des boîtes du gt, à peine plus que Yolov5l (71.3 %). 20 % des boîtes du gt ne
  sont trouvées par aucun des quatre détecteurs ; 94 % d'entre elles sont couvertes à
  plus de 50 % par une autre personne du gt (74 % à plus de 80 %), contre 38 % (11 %)
  pour les boîtes trouvées. Ce sont des personnes cachées, que le gt annote quand même :
  aucun détecteur ne peut les voir.
- **Beaucoup de « fausses » détections sont de vraies personnes non annotées** : au bord
  de l'image, derrière les vitrines, dans les magasins
  (`figures/F_yolo26x_false_detections_f14.png` : blanc = gt, vert = bonne détection,
  rouge = détection sans personne du gt). Le gt n'annote personne sous 127 px de haut,
  alors que 17 % des fausses détections de YOLO26x font moins de 120 px. Retirer ces
  petites boîtes donne +0.4 HOTA (44.59 et 47.18, `tune_detections.py`), mais c'est un
  réglage sur la façon d'annoter cette séquence : il n'est pas gardé.

**Interpolation des trous** (`--interpolate`) : idée testée pour retrouver les
personnes cachées, quasiment sans effet (`uv run tune_appearance.py yolo26x` : de -0.03
à +0.46 HOTA selon le tracker, -0.55 pour le tracker final ; la DetA baisse toujours).
Avec le tracker final sur YOLO26x (`uv run analysis.py interpolation`), seulement 30 à
39 % des boîtes ajoutées tombent sur une personne du gt, et les deux extrémités du trou
ne sont sur une personne du gt que dans 20 à 29 % des cas : la plupart des trous
appartiennent à des tracks sur des personnes non annotées. Les boîtes ajoutées sont alors surtout des faux
positifs, qui compensent les vraies personnes cachées retrouvées.

| Trou (frames) | Trous | Deux extrémités sur le gt | Boîtes ajoutées | Dont sur une personne du gt |
|---|---|---|---|---|
| 1-5 | 111 | 29 % | 200 | 36 % |
| 6-15 | 41 | 27 % | 397 | 39 % |
| 16-30 | 20 | 20 % | 414 | 30 % |
| 31-60 | 13 | 23 % | 533 | 30 % |

### Partie IV : vrai modèle de ré-identification (ReID)

Le CNN ImageNet ne se généralisait pas. Il est remplacé par un modèle entraîné à
distinguer des personnes : YOLO26m-ReID d'Ultralytics (entraîné sur MSMT17, 1041
identités, entrée 448×448, vecteur de 512), lu avec `onnxruntime`
(`--descriptor reid`). Même protocole (`uv run tune_appearance.py reid`) : grille de
40 configurations sur Yolov5l, meilleure β = 0.5, seuil 0.3, mémoire 30 (seuil au bord
bas de la grille). Lignes YOLO26x : `uv run tune_appearance.py yolo26x`.

| Détections | Kalman réglé | Apparence histogramme | Apparence CNN | Apparence ReID |
|---|---|---|---|---|
| Yolov5l (réglage), HOTA (IDSW) | 44.62 (41) | 45.14 (37) | 46.05 (28) | **47.11** (36) |
| Yolov5s (vérif.) | 43.97 (61) | 44.36 (39) | 42.05 (37) | **44.91** (34) |
| public-dataset (vérif.) | 23.71 (183) | 24.21 (161) | 22.81 (181) | **26.06** (143) |
| YOLO26x | 46.77 (38) | 46.52 (39) | 45.20 (30) | **46.82** (34) |
| YOLO26x + `--interpolate` | 46.90 (34) | 46.58 (35) | 45.17 (30) | **47.28** (29) |

- Le ReID est le meilleur descripteur sur toutes les détections, y compris
  celles qui n'ont pas servi au réglage (+0.9 à +2.4 HOTA par rapport à Kalman
  réglé, le gain vient de l'AssA). Contrairement au CNN ImageNet, il se généralise.
- Avec YOLO26x, le gain du ReID devient négligeable (+0.05 sans interpolation,
  +0.4 avec) : les gains du détecteur et de l'apparence ne s'additionnent pas.
  Les paramètres ont été réglés sur Yolov5l, pas sur YOLO26x.
- Coût (tableau du bilan, `evaluate.py`) : environ 1 image par seconde avec le calcul
  des descripteurs, soit environ 140 ms par boîte avec YOLO26x, très loin du temps
  réel. Le tracking seul reste à environ 1700 FPS.

**Réglage sur YOLO26x** (`uv run tune_appearance.py grid`, 216 configurations : β,
seuil de S, mémoire, `std_acc`, `std_meas`) :

| β | Seuil | Mémoire | `std_acc` | `std_meas` | HOTA | AssA | IDF1 | IDSW |
|---|---|---|---|---|---|---|---|---|
| 0.5 | 0.4 | 60 | 0.25 | 20 | **49.45** | 49.63 | 66.77 | 40 |
| **0.25** | **0.15** | **60** | **0.25** | **10** | 49.34 | 49.44 | 67.40 | **28** |
| 0.25 | 0.4 | 60 | 0.5 | 10 | 49.30 | 48.77 | 67.35 | 38 |
| 0.5 | 0.4 | 60 | 0.5 | 10 | 49.29 | 48.69 | 66.90 | 36 |

Les dix meilleures configurations sont entre 49.08 et 49.45 : l'optimum est un plateau,
pas un point isolé. La configuration gardée (en gras, deuxième) a été choisie lors d'une
première grille ; la grille relancée avec le code final en trouve une autre à +0.11 HOTA,
un écart du niveau du bruit. Elle est gardée parce qu'elle fait beaucoup moins de
changements d'identité (28 contre 40) avec un meilleur IDF1. Contre 46.82 avec les
paramètres réglés sur Yolov5l.

- **Ces paramètres ne se transfèrent pas** : sur Yolov5l, Yolov5s et
  public-dataset, ils font moins bien que les paramètres réglés sur Yolov5l
  (46.71 contre 47.11, 44.76 contre 44.91, 24.32 contre 26.06). Les bons paramètres
  dépendent du détecteur : avec les détections plus propres de YOLO26x, l'IoU
  peut avoir plus de poids (β = 0.25) et le seuil être plus bas.
- Le score de 49.34 est réglé sur la vérité terrain de la séquence évaluée : il est
  optimiste. L'optimum est encore au bord de la grille (mémoire 60 pour toutes les
  meilleures, et β ou le seuil à une extrémité).
- L'interpolation fait baisser ce score (48.79) : avec une mémoire de 60 frames,
  les trous interpolés sont plus longs et plus souvent faux.
- Effet moyen de chaque paramètre sur la grille : β et le seuil comptent le plus
  (HOTA moyenne 47.8 / 45.3 / 42.4 pour β = 0.25 / 0.5 / 0.75 ; 43.0 / 43.8 / 46.4 /
  47.4 pour un seuil de 0.15 / 0.2 / 0.3 / 0.4), la mémoire et le bruit de Kalman
  beaucoup moins (au plus 0.7 point d'écart moyen). En moyenne un seuil haut est
  meilleur, mais le meilleur couple est un seuil bas avec β = 0.25 : les deux
  paramètres ne se règlent pas séparément.
- Ces valeurs sont les valeurs par défaut de `--tracker appearance` dans `main.py`.
- Meilleur score obtenu : **49.34 HOTA** (YOLO26x + ReID réglé), contre 42.72 pour
  le Kalman du sujet sur Yolov5l.

### Partie IV : bilan avec le protocole de la Partie III

Tracker final = `uv run main.py <détections> --tracker appearance` : Kalman + ReID
YOLO26m, S = 0.75·IoU + 0.25·cos, seuil 0.15, mémoire 60 frames, `std_acc` 0.25,
`std_meas` 10 (réglés sur YOLO26x). Mêmes détections pour les trois trackers, un seul
lancement de `uv run evaluate.py` pour tout le tableau.

| Détections | Tracker | HOTA | DetA | AssA | IDF1 | IDSW | FPS (tracking) | FPS (avec ReID) |
|---|---|---|---|---|---|---|---|---|
| Yolov5s | IoU (Partie I) | 39.83 | 44.87 | 36.28 | 49.58 | 64 | 17885 | 17885 |
| Yolov5s | Kalman (Partie II) | 41.26 | 44.91 | 38.83 | 51.70 | 63 | 3931 | 3931 |
| Yolov5s | Final (Partie IV) | **44.76** | 43.80 | 46.55 | 60.51 | 40 | 2934 | 1.35 |
| Yolov5l | IoU (Partie I) | 41.69 | 46.65 | 38.09 | 51.57 | 59 | 9488 | 9488 |
| Yolov5l | Kalman (Partie II) | 42.72 | 47.08 | 39.56 | 52.91 | 52 | 2468 | 2468 |
| Yolov5l | Final (Partie IV) | **46.71** | 46.42 | 47.57 | 62.77 | 33 | 1799 | 0.92 |
| public-dataset | IoU (Partie I) | 19.15 | 31.45 | 11.92 | 22.72 | 203 | 4366 | 4366 |
| public-dataset | Kalman (Partie II) | 20.94 | 31.33 | 14.42 | 25.06 | 183 | 1541 | 1541 |
| public-dataset | Final (Partie IV) | **24.32** | 30.91 | 19.35 | 32.49 | 169 | 920 | 0.82 |
| YOLO26x | IoU (Partie I) | 44.01 | 50.18 | 39.29 | 54.99 | 58 | 7679 | 7679 |
| YOLO26x | Kalman (Partie II) | 44.21 | 50.18 | 39.65 | 55.29 | 57 | 2661 | 2661 |
| YOLO26x | Final (Partie IV) | **49.34** | 49.64 | 49.44 | 67.40 | 28 | 1749 | 0.88 |

- **Par rapport à Kalman (Partie II)**, avec les mêmes détections : +3.4 à +5.1 points
  de HOTA, +7 à +12 d'IDF1, moins de changements d'identité partout (57 → 28 avec
  YOLO26x). Le gain vient de l'association (AssA +5 à +10) ; la DetA baisse un peu
  (-0.4 à -1.1).
- **Vitesse** (mêmes conditions de mesure qu'en Partie III) : « FPS (tracking) »
  mesure le tracking seul, sur un cœur performant. « FPS (avec ReID) » ajoute la lecture
  des images et le calcul des descripteurs (mesuré sur 1 frame sur 25, puis extrapolé) ;
  onnxruntime répartit ce calcul sur les 12 threads du processeur, malgré `taskset`.
  Résultat : environ 1 image par seconde sur CPU, loin du temps réel. Le détecteur n'est compté dans aucune colonne : YOLO26x tourne hors ligne
  à environ 0.9 image par seconde sur CPU (10 min pour 525 frames).
- **Réglage optimiste** : les paramètres sont réglés sur la vérité terrain de YOLO26x.
  Sur les autres détections, ils restent meilleurs que Kalman, mais moins bons que ceux
  réglés sur Yolov5l (voir la section précédente).

**Où il aide et où il ne suffit pas** (`uv run analysis.py final`, détections YOLO26x,
même classement des changements d'identité que pour la Partie III) :

| Tracker | IDSW | Disparition 1-5 frames | 6-30 | 31-60 | > 60 | Échange | Autre | Rapide |
|---|---|---|---|---|---|---|---|---|
| IoU (Partie I) | 58 | 3 | 40 | 11 | 2 | 1 | 1 | 9 |
| Kalman (Partie II) | 57 | 2 | 40 | 11 | 2 | 1 | 1 | 9 |
| Kalman réglé | 38 | 2 | 21 | 10 | 2 | 2 | 1 | 5 |
| Final (Partie IV) | 28 | 2 | 14 | 7 | 2 | 2 | 1 | 4 |

- Le gain est là où la Partie III l'annonçait : les disparitions de 6 à 60 frames
  (51 → 21 changements). Kalman réglé en fait déjà une partie (51 → 31) grâce à sa
  mémoire ; la mémoire de 60 frames et l'apparence ajoutent le reste (31 → 21), même
  quand la boîte prédite a trop dérivé pour l'IoU seule.
- Au-delà de 60 frames (2 cas), rien ne change : la track est déjà supprimée. Il reste
  aussi 21 changements entre 6 et 60 frames ; leurs causes n'ont pas été analysées une
  par une.
- **Les échanges** passent de 1 à 2 (et de 3 à 6 avec Yolov5l), mais Kalman réglé, sans
  apparence, en fait autant : la hausse vient des réglages (seuil plus bas, mémoire plus
  longue), pas de l'apparence. L'apparence peut quand même causer ses propres échanges
  (figure ci-dessous) ; il n'y a pas de limite de distance sur une association portée
  surtout par l'apparence.

Figures (`uv run analysis.py final`, une ligne par tracker : IoU, Kalman Partie II,
Kalman réglé, tracker final ; contour blanc = la personne suivie dans la vérité terrain) :

- `figures/E_yolo26x_final_keeps_gap53_f372.png` : une personne cachée 53 frames dans
  la foule (frames 318 à 372). L'IoU, Kalman et même Kalman réglé (mémoire de 30
  frames) lui donnent un nouvel identifiant (47 → 85, 47 → 86, 11 → 52) ; le tracker
  final garde 11.
- `figures/E_yolo26x_final_loses_swap_f462.png` : la limite. À la frame 462, l'homme
  en t-shirt blanc croise d'autres personnes ; le tracker final lui donne un identifiant
  qui appartenait à une autre personne (23 → 26) et le garde 15 frames plus tard, alors
  que les trois autres trackers gardent le leur (103, 104, 28).

## PyCharm

Utiliser `.venv/bin/python` comme interpréteur du projet et `main.py`
comme script, avec le dossier du dépôt comme répertoire de travail.

Pour ajouter une dépendance au projet : `uv add nom-du-paquet`.
Versionner `pyproject.toml`, `.python-version` et `uv.lock` pour partager
le même environnement.

## Organisation du code

- `main.py` : le tracker (IoU + hongrois, option Kalman, option apparence), les arguments,
  l'affichage, la vidéo et l'export MOT.
- `KalmanFilter.py` : modèle mathématique du filtre de Kalman.
- `Appearance.py` : descripteurs d'apparence (histogramme de couleurs, MobileNetV3, ReID YOLO26m).
- `detect.py` : détections YOLO26x générées hors ligne (Partie IV).
- `evaluate.py` : évaluation avec TrackEval (HOTA, IDF1, IDSW, FPS) des trois trackers.
- `tune.py`, `tune_appearance.py`, `tune_detections.py` : recherche d'hyperparamètres
  (Kalman, apparence, filtrage des détections YOLO26x).
- `analysis.py` : analyses par rapport à la vérité terrain (changements d'identité,
  détections manquées, interpolation) et toutes les figures.

Le filtre est implémenté localement avec NumPy, conformément à la partie II
du sujet (§ 1), puis importé par le tracker comme demandé au § 2.1.
Son constructeur reçoit les six paramètres `dt`, `u_x`, `u_y`, `std_acc`,
`x_std_meas`, `y_std_meas`. Chaque piste initialise ensuite son propre état
`[cx, cy, 0, 0]` à partir du centroïde de sa détection. Les six paramètres
sont explicités en tête de `main.py` ; leurs valeurs numériques
(hors accélération et vitesse initiale nulles) sont des choix du projet,
car le sujet n’en impose pas.
