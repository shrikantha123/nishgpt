from functools import lru_cache

from sqlalchemy import create_engine

from exception.client_exception import RecordManagerError
from settings import Settings, settings

try:
    # Needs the `greenlet` package (listed in requirements.txt).
    from langchain_community.indexes._sql_record_manager import SQLRecordManager
except ImportError:
    try:
        from langchain_classic.indexes._sql_record_manager import SQLRecordManager
    except ImportError:
        SQLRecordManager = None


@lru_cache(maxsize=10)
def get_sql_record_manager(
    settings_obj: Settings,
    namespace: str | None = None,
    db_uri: str | None = None
):
    """Get cached SQL record manager.

    Args:
        settings_obj: Settings object (falls back to the default settings if falsy).
        namespace: Record manager namespace. If None, uses settings_obj.namespace.
        db_uri: Database URI for storing records. If None, uses settings_obj.db_uri.

    Returns:
        Cached SQLRecordManager instance.

    Raises:
        RecordManagerError: If SQLRecordManager is unavailable or initialisation fails.
    """
    if SQLRecordManager is None:
        raise RecordManagerError(
            error_code="RECORD_MANAGER_NOT_AVAILABLE",
            details="SQLRecordManager could not be imported; install langchain-community and greenlet"
        )
    try:
        _settings = settings_obj or settings
        engine = create_engine(db_uri or _settings.db_uri)
        record_manager = SQLRecordManager(namespace or _settings.namespace, engine=engine)
        record_manager.create_schema()
        return record_manager
    except Exception as e:
        raise RecordManagerError(
            error_code="RECORD_MANAGER_INIT_FAILED",
            details=f"Failed to initialize SQL record manager: {e}"
        ) from e
