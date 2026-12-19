from functools import lru_cache
try:
    from langchain.indexes import SQLRecordManager
except ImportError:
    try:
        from langchain_classic.indexes import SQLRecordManager
    except ImportError:
        SQLRecordManager = None
from sqlalchemy import create_engine
from settings import Settings, settings
from exception.client_exception import RecordManagerError


@lru_cache(maxsize=10)
def get_sql_record_manager(
    settings_obj: settings,
    namespace: str | None = None,
    db_uri: str | None = None
):
    """Get cached SQL record manager.

    Args:
        namespace: Namespace for the record manager. If None, uses settings_obj.namespace.
        db_uri: Database URI for storing records. If None, uses settings_obj.db_uri.
        settings_obj: Settings object. If None, uses default settings.

    Returns:
        Cached SQLRecordManager instance or None if not available.

    """
    if SQLRecordManager is None:
        raise RecordManagerError(
            error_code="RECORD_MANAGER_NOT_AVAILABLE",
            details="SQLRecordManager is not available in current langchain version"
        )
    try:
        _settings = settings_obj or settings
        engine = create_engine(db_uri or _settings.db_uri)
        record_manager = SQLRecordManager(namespace or _settings.namespace, engine)
        record_manager.create_schema()
        return record_manager
    except Exception as e:
        raise RecordManagerError(
            error_code="RECORD_MANAGER_INIT_FAILED",
            details=f"Failed to initialize SQL record manager: {e}"
        ) from e
