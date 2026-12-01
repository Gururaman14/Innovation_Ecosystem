import os
import sys
import unittest
from unittest.mock import patch

from src.storage import FileSystemDataRepository, create_repository, get_storage_backend_name
from src.storage.postgresql import PostgreSQLDataRepository


class TestBackendFactory(unittest.TestCase):

    def test_unset_env_defaults_to_filesystem(self):
        with patch.dict(os.environ, {}, clear=True):
            self.assertEqual(get_storage_backend_name(), "filesystem")
            repo = create_repository()
            self.assertIsInstance(repo, FileSystemDataRepository)

    def test_blank_env_defaults_to_filesystem(self):
        with patch.dict(os.environ, {"INNOVATION_STORAGE_BACKEND": "   "}, clear=True):
            self.assertEqual(get_storage_backend_name(), "filesystem")
            repo = create_repository()
            self.assertIsInstance(repo, FileSystemDataRepository)

    def test_explicit_filesystem_backend(self):
        with patch.dict(os.environ, {"INNOVATION_STORAGE_BACKEND": "FileSystem"}, clear=True):
            self.assertEqual(get_storage_backend_name(), "filesystem")
            repo = create_repository()
            self.assertIsInstance(repo, FileSystemDataRepository)

    def test_explicit_postgresql_backend_without_live_connection(self):
        with patch.dict(
            os.environ,
            {
                "INNOVATION_STORAGE_BACKEND": "PostgreSQL",
                "INNOVATION_DB_HOST": "pg-mock-host",
                "INNOVATION_DB_PORT": "5439",
                "INNOVATION_DB_NAME": "innovation_ecosystem",
                "INNOVATION_DB_SCHEMA": "research",
            },
            clear=True,
        ):
            self.assertEqual(get_storage_backend_name(), "postgresql")
            repo = create_repository()
            self.assertIsInstance(repo, PostgreSQLDataRepository)
            self.assertEqual(repo.host, "pg-mock-host")
            self.assertEqual(repo.port, 5439)
            self.assertEqual(repo.database, "innovation_ecosystem")
            self.assertEqual(repo.schema, "research")

    def test_invalid_or_inmemory_backend_rejected_explicitly(self):
        for bad_val in ("memory", "in_memory", "sqlite", "postgres_invalid"):
            with patch.dict(os.environ, {"INNOVATION_STORAGE_BACKEND": bad_val}, clear=True):
                with self.assertRaises(ValueError):
                    get_storage_backend_name()
                with self.assertRaises(ValueError):
                    create_repository()

    def test_lazy_postgresql_import(self):
        saved_pg = sys.modules.pop("src.storage.postgresql", None)
        try:
            with patch.dict(os.environ, {"INNOVATION_STORAGE_BACKEND": "filesystem"}, clear=True):
                repo = create_repository()
                self.assertIsInstance(repo, FileSystemDataRepository)
                self.assertNotIn("src.storage.postgresql", sys.modules)

            with patch.dict(os.environ, {"INNOVATION_STORAGE_BACKEND": "postgresql"}, clear=True):
                repo = create_repository()
                self.assertIn("src.storage.postgresql", sys.modules)
                self.assertEqual(type(repo).__name__, "PostgreSQLDataRepository")
        finally:
            if saved_pg is not None:
                sys.modules["src.storage.postgresql"] = saved_pg


if __name__ == '__main__':
    unittest.main()
