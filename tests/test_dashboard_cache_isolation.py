import os
import unittest
from unittest.mock import patch

from src.storage import FileSystemDataRepository, InMemoryDataRepository, get_repository_cache_identity
from src.storage.postgresql import PostgreSQLDataRepository
from dashboard.data_loader import load_cached_data
from tests.pg_mock_helpers import _MockConn, _build_synthetic_pg_responses


class TestCacheIsolation(unittest.TestCase):

    def setUp(self):
        load_cached_data.clear()

    def tearDown(self):
        load_cached_data.clear()

    def test_cache_identities_are_distinct_and_credential_free(self):
        secret = "SuperSecretDbPass!999"
        fs_repo = FileSystemDataRepository()
        pg_repo_a = PostgreSQLDataRepository(
            connection_url=f"postgresql://analyst:{secret}@db-a.local:5432/innovation_ecosystem",
            schema="research",
        )
        pg_repo_b = PostgreSQLDataRepository(
            host="db-b.local",
            port=5432,
            database="innovation_ecosystem",
            user="analyst",
            password=secret,
            schema="staging",
        )
        mem_repo = InMemoryDataRepository()

        id_fs = get_repository_cache_identity(fs_repo)
        id_pg_a = get_repository_cache_identity(pg_repo_a)
        id_pg_b = get_repository_cache_identity(pg_repo_b)
        id_mem = get_repository_cache_identity(mem_repo)

        self.assertEqual(len({id_fs, id_pg_a, id_pg_b, id_mem}), 4)
        for ident in (id_fs, id_pg_a, id_pg_b, id_mem):
            self.assertNotIn(secret, ident)

    def test_cached_loader_does_not_collide_between_filesystem_and_postgresql(self):
        pg_responses = _build_synthetic_pg_responses()
        pg_repo = PostgreSQLDataRepository(connect_fn=lambda: _MockConn(pg_responses))

        with patch.dict(os.environ, {"INNOVATION_STORAGE_BACKEND": "filesystem"}, clear=True):
            fs_res = load_cached_data()

        with patch("dashboard.data_loader.create_repository", return_value=pg_repo):
            with patch.dict(os.environ, {"INNOVATION_STORAGE_BACKEND": "postgresql"}, clear=True):
                pg_res = load_cached_data()

        self.assertGreater(len(fs_res[0]), 1)
        self.assertEqual(len(pg_res[0]), 1)
        self.assertEqual(pg_res[6]["artifact_metadata"]["validation_data_sha256"], "pg_sha")
        self.assertNotEqual(
            fs_res[6]["artifact_metadata"]["validation_data_sha256"],
            pg_res[6]["artifact_metadata"]["validation_data_sha256"],
        )

    def test_cache_clear_remains_functional(self):
        calls = 0

        def make_conn():
            nonlocal calls
            calls += 1
            return _MockConn(_build_synthetic_pg_responses())

        pg_repo = PostgreSQLDataRepository(connect_fn=make_conn)
        load_cached_data(_repository=pg_repo)
        first_count = calls
        load_cached_data(_repository=pg_repo)
        self.assertEqual(calls, first_count)

        load_cached_data.clear()
        load_cached_data(_repository=pg_repo)
        self.assertGreater(calls, first_count)


if __name__ == '__main__':
    unittest.main()
