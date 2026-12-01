"""
Storage abstraction package for the Innovation Ecosystem Analytics platform.
Provides protocol interfaces, backend implementations, and explicit backend selection
for research data access.
"""

import hashlib
import os
import sys
from typing import Any, Optional

from src.storage.interface import DataRepository
from src.storage.filesystem import FileSystemDataRepository
from src.storage.memory import InMemoryDataRepository

STORAGE_BACKEND_ENV_VAR = "INNOVATION_STORAGE_BACKEND"
SUPPORTED_STORAGE_BACKENDS = ("filesystem", "postgresql")


def get_storage_backend_name(backend: Optional[str] = None) -> str:
    """
    Resolve and validate the explicitly configured storage backend name.
    Defaults to 'filesystem' when unset or blank.
    """
    raw = backend if backend is not None else os.environ.get(STORAGE_BACKEND_ENV_VAR)
    if raw is None or not str(raw).strip():
        return "filesystem"

    normalized = str(raw).strip().lower()
    if normalized not in SUPPORTED_STORAGE_BACKENDS:
        raise ValueError(
            f"Unsupported storage backend {raw!r}. "
            f"Supported backends: {', '.join(SUPPORTED_STORAGE_BACKENDS)}."
        )
    return normalized


def create_repository(backend: Optional[str] = None, **kwargs: Any) -> DataRepository:
    """
    Instantiate the explicitly selected DataRepository backend.
    Lazily imports PostgreSQLDataRepository only when 'postgresql' is selected.
    """
    selected = get_storage_backend_name(backend)
    if selected == "filesystem":
        return FileSystemDataRepository(**kwargs)

    from src.storage.postgresql import PostgreSQLDataRepository

    return PostgreSQLDataRepository(**kwargs)


def get_repository_cache_identity(repository: DataRepository) -> str:
    """
    Return a deterministic, credential-free cache identity string for a repository instance.
    Ensures distinct backends or target configurations never collide in Streamlit caches.
    """
    if isinstance(repository, FileSystemDataRepository):
        cls_name = f"{type(repository).__module__}.{type(repository).__qualname__}"
        base = str(repository.base_dir) if repository.base_dir is not None else ""
        paths_sig = tuple(sorted((k, str(v)) for k, v in repository._paths.items()))
        paths_digest = hashlib.sha256(repr(paths_sig).encode("utf-8")).hexdigest()[:16]
        return f"filesystem:{cls_name}:base={base}:paths={paths_digest}"

    if isinstance(repository, InMemoryDataRepository):
        return f"memory:{id(repository)}"

    # Identify PostgreSQL repositories by sanitized target metadata only (never credentials)
    if hasattr(repository, "host") and hasattr(repository, "database") and hasattr(repository, "schema"):
        connect_fn = getattr(repository, "_connect_fn", None)
        factory_tag = f":factory={id(connect_fn)}" if connect_fn is not None else ""
        return (
            f"postgresql:"
            f"user={getattr(repository, 'user', '')}@"
            f"{getattr(repository, 'host', '')}:{getattr(repository, 'port', '')}/"
            f"{getattr(repository, 'database', '')}"
            f"?schema={getattr(repository, 'schema', '')}"
            f"&gravity={bool(getattr(repository, 'has_gravity_panel', False))}"
            f"{factory_tag}"
        )

    return f"custom:{type(repository).__module__}.{type(repository).__qualname__}:{id(repository)}"


def is_data_repository_error(exc: BaseException) -> bool:
    """
    Detect PostgreSQL backend connection/query failures without eagerly importing
    src.storage.postgresql when filesystem backend is active.
    """
    if "src.storage.postgresql" in sys.modules:
        from src.storage.postgresql import DataRepositoryError
        return isinstance(exc, DataRepositoryError)
    return any(cls.__name__ == "DataRepositoryError" for cls in type(exc).__mro__)


def is_data_repository_connection_error(exc: BaseException) -> bool:
    """Detect PostgreSQL connection failures without eagerly importing psycopg2."""
    if "src.storage.postgresql" in sys.modules:
        from src.storage.postgresql import DataRepositoryConnectionError
        return isinstance(exc, DataRepositoryConnectionError)
    return any(cls.__name__ == "DataRepositoryConnectionError" for cls in type(exc).__mro__)


def is_layer_a_excluded_error(repository: Optional[DataRepository], exc: BaseException) -> bool:
    """
    Determine whether a FileNotFoundError reflects the intentional exclusion of
    Layer A gravity panel from a non-filesystem backend (such as PostgreSQL).
    """
    if not isinstance(exc, FileNotFoundError) or repository is None:
        return False
    if isinstance(repository, FileSystemDataRepository):
        return False
    msg = str(exc).lower()
    has_panel = getattr(repository, "has_gravity_panel", None)
    if has_panel is True:
        return False
    return ("gravity_panel" in msg) or ("layer_a_gravity_panel" in msg)


__all__ = [
    "DataRepository",
    "FileSystemDataRepository",
    "InMemoryDataRepository",
    "STORAGE_BACKEND_ENV_VAR",
    "SUPPORTED_STORAGE_BACKENDS",
    "get_storage_backend_name",
    "create_repository",
    "get_repository_cache_identity",
    "is_data_repository_error",
    "is_data_repository_connection_error",
    "is_layer_a_excluded_error",
]
