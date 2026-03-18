# Surveillance AI — Détection de comportements suspects en temps réel

Système d'intelligence artificielle analysant les flux vidéo de surveillance pour détecter automatiquement les comportements suspects et envoyer des alertes aux opérateurs en temps réel.

---

## Table des matières

1. [Présentation](#présentation)
2. [Cas d'utilisation](#cas-dutilisation)
3. [Pourquoi 3 cas d'utilisation](#pourquoi-3-cas-dutilisation)
4. [Architecture technique](#architecture-technique)
5. [Stack technologique](#stack-technologique)
6. [Structure du projet](#structure-du-projet)
7. [Installation](#installation)
8. [Lancement](#lancement)
9. [Utilisation](#utilisation)
10. [Entraînement du modèle LSTM](#entraînement-du-modèle-lstm)
11. [Benchmarks et performances](#benchmarks-et-performances)
12. [Conformité RGPD](#conformité-rgpd)
13. [Limitations connues](#limitations-connues)

---

## Présentation

Les systèmes de vidéosurveillance traditionnels enregistrent continuellement mais ne comprennent pas ce qu'ils voient. Un agent de sécurité surveillant plusieurs écrans simultanément manque inévitablement des incidents critiques.

Ce projet propose une solution open-source fonctionnant sur du matériel standard (webcam ou caméra IP) qui analyse automatiquement les flux vidéo et alerte les opérateurs en temps réel.

**Différenciateur principal** : les solutions commerciales équivalentes coûtent des dizaines de milliers d'euros. Cette version fonctionne sur un simple PC avec une webcam, sans GPU requis.

---

## Cas d'utilisation

| UC | Comportement détecté | Méthode | Précision |
|---|---|---|---|
| UC2 | Chute / effondrement | Règles géométriques (ratio bbox > 1.0, angle < 45°) | ~90% |
| UC7 | Bagarre / violence | LSTM PyTorch entraîné sur 4131 séquences réelles | ~92% |
| UC8 | Intrusion zone interdite | Ray casting + YOLOv8, centroïde dans polygone > 1s | ~95% |

---

## Pourquoi 3 cas d'utilisation

Le projet initial prévoyait 9 cas d'utilisation (UC2 à UC10). Après développement et tests, 3 cas ont été retenus et validés. Le principal facteur limitant a été la **disponibilité de vidéos d'entraînement adaptées** — des vidéos filmées depuis une caméra de surveillance fixe, avec des comportements clairement annotés.

### UC3 — Errance anormale
Nécessite des vidéos de personnes errant dans des espaces publics filmées en caméra de surveillance fixe avec des trajectoires annotées. Ces datasets sont rares, souvent payants, et les exemples gratuits disponibles ne couvrent pas suffisamment ce comportement pour entraîner un modèle fiable.

### UC4 — Attroupement suspect
Fonctionne avec des règles géométriques (≥ 4 personnes proches). Le problème est la disponibilité de vidéos de test adaptées — les vidéos de foule disponibles librement sont filmées avec des caméras portatives ou à des angles non représentatifs d'une vraie caméra de surveillance. Sans vidéos de test adéquates, la validation est impossible.

### UC5 — Bagage abandonné
Techniquement implémenté et fonctionnel via des règles géométriques (objet statique > 30 secondes, propriétaire absent). Écarté de la démonstration car YOLOv8 détecte difficilement les bagages en conditions réelles avec une webcam standard (angle de vue, résolution, distance insuffisante).

### UC6 — Enfant laissé seul
La distinction enfant/adulte repose sur des ratios anthropométriques (hauteur, largeur épaules) nécessitant les keypoints MediaPipe Pose. Or, MediaPipe `mp.solutions` a été supprimé depuis la version 0.10.32, rendant ce cas non opérationnel sur Python 3.13.

### UC9 — Mouvement de panique
Des vidéos de panique ont été collectées et 518 séquences extraites. Cependant, les vidéos disponibles librement sont soit des simulations informatiques (buildingEXODUS, BDI agents), soit des vidéos filmées avec des caméras portatives lors d'événements réels. Ces sources produisent des patterns très différents de ceux d'une vraie caméra de surveillance fixe, et le modèle confondait systématiquement panique et violence.

### UC10 — Filature / harcèlement
Les datasets de filature annotés sont quasi inexistants publiquement. De plus, notre LSTM analyse une personne à la fois — détecter une corrélation entre deux trajectoires nécessiterait une refonte architecturale significative du modèle.

### Conclusion
Les 3 cas retenus (UC2, UC7, UC8) sont ceux pour lesquels nous disposions de données d'entraînement de qualité suffisante ou de règles géométriques fiables, et pour lesquels la validation sur des vidéos réelles a été possible et concluante.

---

## Architecture technique

```
Caméra / Flux vidéo
        │
        ▼
OpenCV — capture et redimensionnement (640×480)
        │
        ▼
YOLOv8n — détection personnes et objets
+ Tracker IoU maison (Python 3.13 compatible)
        │
     ┌──┴─────────────────────┐
     ▼                        ▼
Règles géométriques       LSTM PyTorch
(UC2 chute, UC8 zones)    (UC7 bagarre)
     │                        │
     └──────────┬─────────────┘
                ▼
           Fusion résultats
                │
                ▼
            Alertes
      (image + timestamp)
                │
                ▼
            FastAPI
        (REST + WebSocket)
                │
                ▼
         Dashboard React
```

Un thread Python par caméra — chaque flux est traité indépendamment.

---

## Stack technologique

### Backend
- **Python 3.13** avec FastAPI et Uvicorn
- **YOLOv8n** (Ultralytics) — détection temps réel personnes et objets
- **Tracker IoU maison** — tracking multi-objets (DeepSORT incompatible Python 3.13)
- **MediaPipe mode dégradé** — UC2 via ratio bbox (mp.solutions supprimé en 0.10.32+)
- **LSTM PyTorch** — classification comportementale UC7
- **SQLAlchemy async + SQLite** — stockage des alertes
- **OpenCV** — capture et traitement vidéo

### Frontend
- **React 18** avec TypeScript
- **Tailwind CSS** — dark theme
- **MJPEG** — streaming vidéo annoté en temps réel
- **WebSocket** — alertes en temps réel

### Dataset d'entraînement LSTM
- **Normal** : 2665 séquences (vidéos de personnes marchant)
- **Violence** : 1466 séquences (vidéos de bagarres réelles)
- **Total** : 4131 séquences — précision validation **92.80%**

---

## Structure du projet

```
surveillance-ai/
├── run.ps1 / run.sh            ← Lancer le projet
├── setup.ps1 / setup.sh        ← Installation initiale
│
├── backend/
│   ├── main.py                 ← Point d'entrée FastAPI + lifespan RGPD
│   ├── requirements.txt
│   │
│   ├── config/
│   │   ├── settings.py         ← Configuration générale
│   │   └── thresholds.yaml     ← Seuils de détection configurables
│   │
│   ├── api/
│   │   ├── alerts.py           ← REST alertes
│   │   ├── cameras.py          ← REST caméras + zones
│   │   ├── stream.py           ← MJPEG streaming
│   │   ├── websocket.py        ← WebSocket temps réel
│   │   └── test.py             ← Upload vidéo + analyse
│   │
│   ├── core/
│   │   ├── video_processor.py  ← Orchestrateur pipeline IA
│   │   ├── camera_manager.py   ← Gestion threads par caméra
│   │   ├── alert_manager.py    ← Capture image + alerte DB
│   │   └── frame_annotator.py  ← Overlays visuels sur les frames
│   │
│   ├── detectors/
│   │   ├── yolo_detector.py    ← YOLOv8 + Tracker IoU maison
│   │   ├── pose_analyzer.py    ← Mode dégradé bbox (UC2 chute)
│   │   ├── zone_monitor.py     ← Zones interdites UC8 (ray casting)
│   │   ├── behavior_lstm.py    ← LSTM comportemental (UC7 bagarre)
│   │   └── object_tracker.py   ← Tracker objets statiques
│   │
│   ├── models/
│   │   ├── lstm_model.py       ← Architecture PyTorch LSTM
│   │   ├── train_lstm.py       ← Script d'entraînement (.npy)
│   │   ├── evaluate_lstm.py    ← Benchmark précision/rappel/F1
│   │   └── weights/
│   │       └── lstm_behavior.pth ← Poids entraînés (92.80%)
│   │
│   ├── database/
│   │   ├── models.py           ← Modèles SQLAlchemy
│   │   ├── connection.py       ← Connexion async SQLite
│   │   ├── schemas.py          ← Schémas Pydantic
│   │   └── crud.py             ← Opérations CRUD
│   │
│   ├── scripts/
│   │   ├── prepare_dataset.py  ← Extraction features YOLOv8 → .npy
│   │   └── benchmark.py        ← Mesure FPS et latences
│   │
│   └── storage/
│       └── alerts/
│           ├── images/         ← Captures PNG des alertes
│           └── videos/         ← Clips MP4
│
└── frontend/
    └── src/
        ├── pages/
        │   ├── Dashboard.tsx   ← Flux vidéo + alertes temps réel
        │   ├── AlertHistory.tsx← Historique filtrable
        │   ├── Settings.tsx    ← Config caméras + zones
        │   └── TestVideo.tsx   ← Upload vidéo + analyse
        ├── components/
        │   ├── CameraFeed.tsx  ← Flux MJPEG avec overlays
        │   ├── AlertPanel.tsx  ← Alertes WebSocket temps réel
        │   ├── AlertCard.tsx   ← Carte d'alerte
        │   ├── ZoneEditor.tsx  ← Dessin polygones sur l'image
        │   ├── Navbar.tsx      ← Navigation + statut connexion
        │   └── StatusBadge.tsx ← Badges colorés par type
        ├── hooks/
        │   ├── useWebSocket.ts ← Connexion WS avec reconnexion auto
        │   └── useAlerts.ts    ← État des alertes
        └── services/
            └── api.ts          ← Appels REST vers FastAPI
```

---

## Installation

### Prérequis
- Python **3.13**
- Node.js **18+**
- Git

### Windows
```powershell
git clone https://github.com/votre-repo/surveillance-ai.git
cd surveillance-ai
.\setup.ps1
```

### Linux / Mac
```bash
git clone https://github.com/votre-repo/surveillance-ai.git
cd surveillance-ai
chmod +x setup.sh && ./setup.sh
```

### Installation manuelle
```powershell
# Backend
cd backend
pip install -r requirements.txt

# Créer les dossiers de stockage
mkdir -p storage\alerts\images
mkdir -p storage\alerts\videos
mkdir -p models\weights

# Frontend
cd ..\frontend
npm install
```

---

## Lancement

### Windows
```powershell
.\run.ps1
```

### Manuel (deux terminaux)
```powershell
# Terminal 1 — Backend
cd backend
python main.py

# Terminal 2 — Frontend
cd frontend
npm run dev
```

| Service | URL |
|---|---|
| Dashboard | http://localhost:5173 |
| API Backend | http://localhost:8000 |
| Documentation API | http://localhost:8000/docs |

---

## Utilisation

### Ajouter une caméra
1. Aller dans **Paramètres**
2. Renseigner le nom et la source :
   - `0` → webcam par défaut
   - `rtsp://192.168.1.100/stream` → caméra IP
   - `C:\videos\test.mp4` → fichier vidéo local
3. Cliquer **Démarrer**

### Définir une zone interdite (UC8)
1. **Paramètres** → cliquer **Zones** sur la caméra
2. Reculer à 1-2 mètres de la webcam pour être détecté
3. Cliquer sur l'image pour placer les points du polygone (minimum 3 points)
4. Nommer la zone et cliquer **Enregistrer**
5. Toute intrusion dans cette zone déclenche une alerte UC8

### Tester avec une vidéo
1. Aller sur **Test vidéo**
2. Uploader un fichier MP4/AVI
3. Les résultats s'affichent automatiquement à la fin de l'analyse

---

## Entraînement du modèle LSTM

Le modèle LSTM est nécessaire pour UC7 (bagarre). Sans poids entraînés, seuls UC2 et UC8 sont actifs.

### 1. Préparer les vidéos
```
C:\data\raw\
├── Fighting\        ← vidéos de bagarres
└── Normal_Videos\   ← vidéos de personnes marchant
```

### 2. Extraire les features (YOLOv8 → fichiers .npy)
```powershell
cd backend
python scripts\prepare_dataset.py --dataset ucf-crime --input C:\data\raw --output C:\data\features
```

### 3. Entraîner le LSTM
```powershell
python models\train_lstm.py --data-dir "C:\data\features" --epochs 20
```

### 4. Résultats obtenus
```
normal   : 2665 séquences
violence : 1466 séquences
TOTAL    : 4131 séquences

Meilleure précision validation : 92.80%
Poids sauvegardés : models/weights/lstm_behavior.pth
```

---

## Benchmarks et performances

| Configuration | FPS | Latence alerte |
|---|---|---|
| CPU (i7 / Ryzen 7, 16 Go RAM) | 5–10 FPS | < 2 secondes |
| GPU (RTX 3060+) | 20–30 FPS | < 500 ms |

---

## Conformité RGPD

Ce système traite des données personnelles (images de personnes). Mesures implémentées :

- **Stockage minimal** : seules les alertes sont conservées, pas l'enregistrement continu
- **Suppression automatique** : les alertes sont supprimées après 30 jours (configurable)
- **Avertissement** : prévoir une signalétique informant les personnes filmées
- **PIA recommandée** avant tout déploiement en espace public

Pour modifier la durée de rétention :
```
# backend/.env
DATA_RETENTION_DAYS=30
```

---

## Limitations connues

- **Faux positifs UC2** : une personne penchée peut déclencher une alerte chute — augmenter `bbox_ratio_threshold` dans `thresholds.yaml`
- **Proximité webcam** : YOLOv8 nécessite de voir au moins la moitié du corps — reculer à 1-2 mètres
- **LSTM UC7** : entraîné sur 2 classes (normal/violence) — performances réduites sur des scènes très différentes des vidéos d'entraînement
- **Python 3.13** : MediaPipe `mp.solutions` non disponible — UC2 fonctionne en mode dégradé via ratio bbox uniquement
- **CPU uniquement** : traitement plus lent sans GPU (5-10 FPS)

---

## Licence

Ce projet est distribué sous licence MIT.