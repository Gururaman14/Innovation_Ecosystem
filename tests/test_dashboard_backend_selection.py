import os
import sys
from types import SimpleNamespace
import unittest
from unittest.mock import patch

import dashboard.app as dashboard_app
from src.storage import FileSystemDataRepository, create_repository, get_storage_backend_name
from src.storage.postgresql import PostgreSQLDataRepository


class _DummyResearchRepo:
    backend_name = "postgresql"

    def __init__(self, exists):
        self._exists = exists
        self.checked_ids = []

    def dataset_exists(self, dataset_id):
        self.checked_ids.append(dataset_id)
        return self._exists

class _SidebarStub:
    def __init__(self, root):
        self._root = root

    def markdown(self, text, **kwargs):
        pass

    def radio(self, label, options, **kwargs):
        return list(options)[0]

    def caption(self, text):
        self._root.captions.append(str(text))

class _AppStreamlitStub:
    def __init__(self):
        self.session_state = {}
        self.captions = []
        self.errors = []
        self.stopped = False
        self.sidebar = _SidebarStub(self)

    def set_page_config(self, **kwargs):
        pass

    def markdown(self, text, **kwargs):
        pass

    def error(self, text):
        self.errors.append(str(text))

    def stop(self):
        self.stopped = True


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

    def test_repository_backend_name_attributes(self):
        self.assertEqual(FileSystemDataRepository.backend_name, "filesystem")
        self.assertEqual(PostgreSQLDataRepository.backend_name, "postgresql")
        self.assertEqual(FileSystemDataRepository().backend_name, "filesystem")
        self.assertEqual(PostgreSQLDataRepository().backend_name, "postgresql")

    def test_pg_provisioning_check_respects_postgresql_backend_and_dataset_exists(self):
        fs_repo = FileSystemDataRepository()
        fs_res = _DummyResearchRepo(exists=False)
        self.assertIs(dashboard_app._check_pg_layer_a_provisioned(fs_repo, fs_res), fs_res)
        self.assertEqual(fs_res.checked_ids, [])

        pg_flag_repo = PostgreSQLDataRepository(has_gravity_panel=True)
        pg_res_flag = _DummyResearchRepo(exists=False)
        self.assertIs(dashboard_app._check_pg_layer_a_provisioned(pg_flag_repo, pg_res_flag), pg_res_flag)
        self.assertEqual(pg_res_flag.checked_ids, [])

        pg_repo = PostgreSQLDataRepository(has_gravity_panel=False)
        pg_res_present = _DummyResearchRepo(exists=True)
        self.assertIs(dashboard_app._check_pg_layer_a_provisioned(pg_repo, pg_res_present), pg_res_present)
        self.assertEqual(pg_res_present.checked_ids, ["layer_a_gravity_panel"])

        pg_res_absent = _DummyResearchRepo(exists=False)
        self.assertIsNone(dashboard_app._check_pg_layer_a_provisioned(pg_repo, pg_res_absent))
        self.assertEqual(pg_res_absent.checked_ids, ["layer_a_gravity_panel"])

    def test_dashboard_sidebar_displays_exact_backend_labels(self):
        for expected_label, repo in (
            ("Data backend: POSTGRESQL", PostgreSQLDataRepository(has_gravity_panel=True)),
            ("Data backend: FILESYSTEM", FileSystemDataRepository()),
            ("Data backend: CUSTOM", SimpleNamespace()),
        ):
            st_stub = _AppStreamlitStub()
            dummy_res = _DummyResearchRepo(exists=True)
            with (
                patch.object(dashboard_app, "st", st_stub),
                patch.object(dashboard_app, "apply_custom_styles"),
                patch.object(dashboard_app, "parse_cli_backend", return_value=None),
                patch.object(dashboard_app, "resolve_dashboard_repository", return_value=repo),
                patch.object(dashboard_app, "load_dashboard_datasets", return_value=(None, None, None, None, None, None, {})),
                patch.object(dashboard_app, "resolve_research_repository", return_value=dummy_res),
                patch.object(dashboard_app, "load_dashboard_analytics", return_value={"tables": {}}),
                patch.object(dashboard_app, "dispatch_view"),
            ):
                dashboard_app.main()
            self.assertIn(expected_label, st_stub.captions)


if __name__ == '__main__':
    unittest.main()
