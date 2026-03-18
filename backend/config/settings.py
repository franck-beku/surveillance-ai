# ──────────────────────────────────────────────────────────────────────────────
# config/settings.py
#
# Configuration centrale de l'application via variables d'environnement.
# Les valeurs par défaut sont adaptées au développement local.
# Utilise pydantic-settings pour la validation automatique des types.
# ──────────────────────────────────────────────────────────────────────────────

import yaml
from pathlib import Path
from functools import lru_cache
from pydantic_settings import BaseSettings
from loguru import logger


# Chemin racine du projet backend
BASE_DIR = Path(__file__).resolve().parent.parent


class Settings(BaseSettings):
    """
    Paramètres globaux de l'application.
    Les valeurs peuvent être surchargées via le fichier .env
    ou des variables d'environnement système.
    """

    # ─── Application ───────────────────────────────────────────
    APP_NAME: str = "Surveillance AI"
    APP_VERSION: str = "1.0.0"
    DEBUG: bool = True

    # ─── Serveur FastAPI ───────────────────────────────────────
    HOST: str = "0.0.0.0"
    PORT: int = 8000
    # Origins autorisées pour les requêtes CORS (frontend React)
    CORS_ORIGINS: list = ["http://localhost:3000", "http://127.0.0.1:3000"]

    # ─── Base de données ───────────────────────────────────────
    # SQLite pour le dev local — remplacer par PostgreSQL en prod
    DATABASE_URL: str = f"sqlite+aiosqlite:///{BASE_DIR}/surveillance.db"

    # ─── Stockage fichiers ─────────────────────────────────────
    STORAGE_DIR: str      = str(BASE_DIR / "storage")
    ALERT_IMAGES_DIR: str = str(BASE_DIR / "storage" / "alerts" / "images")
    ALERT_VIDEOS_DIR: str = str(BASE_DIR / "storage" / "alerts" / "videos")

    # ─── Durée de rétention des données (RGPD / Loi 25) ───────
    DATA_RETENTION_DAYS: int = 30

    # ─── Chemins modèles ───────────────────────────────────────
    MODELS_DIR: str  = str(BASE_DIR / "models" / "weights")
    YOLO_MODEL: str  = "yolov8n.pt"
    LSTM_WEIGHTS: str = "lstm_behavior.pth"

    # ─── Fichier de seuils ─────────────────────────────────────
    THRESHOLDS_FILE: str = str(BASE_DIR / "config" / "thresholds.yaml")

    class Config:
        env_file = str(BASE_DIR / ".env")
        env_file_encoding = "utf-8"


class Thresholds:
    """
    Seuils de détection chargés depuis thresholds.yaml.
    Accès : thresholds.fall['bbox_ratio_threshold']
    Rechargeable à chaud sans redémarrer le serveur.
    """

    def __init__(self, path: str):
        self._path = path
        self._data: dict = {}
        self.load()

    def load(self) -> None:
        """Charge ou recharge le fichier YAML."""
        if not Path(self._path).exists():
            logger.warning(f"Fichier de seuils introuvable : {self._path}")
            return
        with open(self._path, "r", encoding="utf-8") as f:
            self._data = yaml.safe_load(f)
        logger.info(f"Seuils chargés depuis {self._path}")

    def __getattr__(self, name: str) -> dict:
        """Accès par attribut : thresholds.fall, thresholds.loitering, etc."""
        if name.startswith("_"):
            raise AttributeError(name)
        return self._data.get(name, {})

    def get(self, section: str, key: str, default=None):
        """Accès sécurisé avec valeur par défaut."""
        return self._data.get(section, {}).get(key, default)


# ─── Instances globales (singletons) ──────────────────────────

@lru_cache(maxsize=1)
def get_settings() -> Settings:
    """Retourne l'instance unique des paramètres (mise en cache)."""
    s = Settings()
    # Créer les dossiers de stockage s'ils n'existent pas
    for d in [s.STORAGE_DIR, s.ALERT_IMAGES_DIR, s.ALERT_VIDEOS_DIR, s.MODELS_DIR]:
        Path(d).mkdir(parents=True, exist_ok=True)
    logger.info(f"Configuration chargée — {s.APP_NAME} v{s.APP_VERSION}")
    return s


@lru_cache(maxsize=1)
def get_thresholds() -> Thresholds:
    """Retourne l'instance unique des seuils (mise en cache)."""
    return Thresholds(get_settings().THRESHOLDS_FILE)


# Exports directs pour les imports rapides
settings   = get_settings()
thresholds = get_thresholds()