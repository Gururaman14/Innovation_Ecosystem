import hashlib
import os
import sys

from src.storage.interface import DataRepository
from src.storage.filesystem import FileSystemDataRepository
from src.storage.memory import InMemoryDataRepository

STORAGE_BACKEND_ENV_VAR = "INNOVATION_STORAGE_BACKEND"
SUPPORTED_STORAGE_BACKENDS = ("filesystem", "postgresql")


def get_storage_backend_name(backend=None):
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


def create_repository(backend=None, **kwargs):
    selected = get_storage_backend_name(backend)
    if selected == "filesystem":
        return FileSystemDataRepository(**kwargs)

    from src.storage.postgresql import PostgreSQLDataRepository
    return PostgreSQLDataRepository(**kwargs)


def get_repository_cache_identity(repository):
    if isinstance(repository, FileSystemDataRepository):
        cls_name = f"{type(repository).__module__}.{type(repository).__qualname__}"
        base = str(repository.base_dir) if repository.base_dir is not None else ""
        paths_sig = tuple(sorted((k, str(v)) for k, v in repository._paths.items()))
        paths_digest = hashlib.sha256(repr(paths_sig).encode("utf-8")).hexdigest()[:16]
        return f"filesystem:{cls_name}:base={base}:paths={paths_digest}"

    if isinstance(repository, InMemoryDataRepository):
        return f"memory:{id(repository)}"

    if hasattr(repository, "host") and hasattr(repository, "database") and hasattr(repository, "schema"):
        connect_fn = getattr(repository, "_connect_fn", None)
        factory_tag = f":factory={id(connect_fn)}" if connect_fn is not None else ""
        return (
            f"postgresql:user={getattr(repository, 'user', '')}@"
            f"{getattr(repository, 'host', '')}:{getattr(repository, 'port', '')}/"
            f"{getattr(repository, 'database', '')}"
            f"?schema={getattr(repository, 'schema', '')}"
            f"&gravity={bool(getattr(repository, 'has_gravity_panel', False))}"
            f"{factory_tag}"
        )

    return f"custom:{type(repository).__module__}.{type(repository).__qualname__}:{id(repository)}"


def _matches_pg_error(exc, cls_name):
    pg_mod = sys.modules.get("src.storage.postgresql")
    if pg_mod is not None:
        return isinstance(exc, getattr(pg_mod, cls_name))
    return any(cls.__name__ == cls_name for cls in type(exc).__mro__)


def is_data_repository_error(exc):
    return _matches_pg_error(exc, "DataRepositoryError")


def is_data_repository_connection_error(exc):
    return _matches_pg_error(exc, "DataRepositoryConnectionError")


def is_layer_a_excluded_error(repository, exc):
    if not isinstance(exc, FileNotFoundError) or repository is None or isinstance(repository, FileSystemDataRepository):
        return False
    if getattr(repository, "has_gravity_panel", None) is True:
        return False
    msg = str(exc).lower()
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
