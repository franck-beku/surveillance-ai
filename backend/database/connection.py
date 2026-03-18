# ──────────────────────────────────────────────────────────────────────────────
# database/connection.py
#
# Gestion de la connexion à la base de données avec SQLAlchemy async.
# Utilise SQLite + aiosqlite pour le développement local.
#
# Usage dans les routes FastAPI :
#   async def my_route(db: AsyncSession = Depends(get_db)):
#       result = await db.execute(select(Alert))
# ──────────────────────────────────────────────────────────────────────────────

from sqlalchemy.ext.asyncio import AsyncSession, create_async_engine, async_sessionmaker
from sqlalchemy.pool import StaticPool
from loguru import logger

from config.settings import settings
from database.models import Base


# ─── Moteur de base de données ────────────────────────────────

# StaticPool est nécessaire pour SQLite en mode async (évite les erreurs
# de connexion multi-thread avec le moteur aiosqlite)
engine = create_async_engine(
    settings.DATABASE_URL,
    echo=settings.DEBUG,        # Affiche les requêtes SQL en mode debug
    connect_args={"check_same_thread": False},  # SQLite uniquement
    poolclass=StaticPool,
)

# Factory de sessions asynchrones
AsyncSessionLocal = async_sessionmaker(
    bind=engine,
    class_=AsyncSession,
    expire_on_commit=False,     # Évite les requêtes lazy après commit
    autocommit=False,
    autoflush=False,
)


# ─── Initialisation des tables ────────────────────────────────

async def init_db() -> None:
    """
    Crée toutes les tables si elles n'existent pas.
    Appelé au démarrage de l'application dans le lifespan FastAPI.
    """
    async with engine.begin() as conn:
        # Crée les tables définies dans models.py
        await conn.run_sync(Base.metadata.create_all)
    logger.info("Base de données initialisée")


async def close_db() -> None:
    """
    Ferme proprement le moteur.
    Appelé à l'arrêt de l'application dans le lifespan FastAPI.
    """
    await engine.dispose()
    logger.info("Connexion base de données fermée")


# ─── Dépendance FastAPI ───────────────────────────────────────

async def get_db() -> AsyncSession:
    """
    Générateur de session de base de données.
    Utilisé comme dépendance dans les routes FastAPI via Depends(get_db).

    Garantit que la session est fermée après chaque requête,
    même en cas d'exception.
    """
    async with AsyncSessionLocal() as session:
        try:
            yield session
            await session.commit()
        except Exception:
            await session.rollback()
            raise
        finally:
            await session.close()