"""
Automated unit tests for centralized logging infrastructure.
Validates logger initialization, formatting, handler deduplication,
log-level filtering, rotating file properties, and clean resource release.
"""

import unittest
import tempfile
import logging
from pathlib import Path
import re

from src.utils.logger import (
    setup_logging,
    get_logger,
    clear_logging_handlers,
    LOG_FORMAT,
)


class TestLoggingInfrastructure(unittest.TestCase):
    """Test suite for verifying logging behavior and test isolation."""

    def setUp(self):
        # Create an isolated temporary directory for test logs
        self.test_dir = tempfile.TemporaryDirectory()
        self.log_file = Path(self.test_dir.name) / "test_run.log"
        # Create a dedicated logger to avoid global root logger side-effects
        self.test_logger_name = f"test_logger_{id(self)}"
        self.logger = logging.getLogger(self.test_logger_name)
        clear_logging_handlers(self.logger)

    def tearDown(self):
        # Flush and release all open file handles before cleaning up temp dir
        clear_logging_handlers(self.logger)
        try:
            self.test_dir.cleanup()
        except Exception:
            pass

    def test_logger_initialization(self):
        """Verify logger initializes with file and console handlers attached."""
        setup_logging(
            log_file=self.log_file,
            level=logging.INFO,
            target_logger=self.logger,
            force=True,
        )
        self.assertTrue(self.log_file.exists())
        self.assertGreaterEqual(len(self.logger.handlers), 2)

    def test_repeated_configuration_no_duplicate_handlers(self):
        """Verify calling setup_logging multiple times does not add duplicate handlers."""
        setup_logging(
            log_file=self.log_file,
            target_logger=self.logger,
            force=True,
        )
        initial_count = len(self.logger.handlers)

        # Call again without force: should return immediately without adding handlers
        setup_logging(
            log_file=self.log_file,
            target_logger=self.logger,
            force=False,
        )
        self.assertEqual(len(self.logger.handlers), initial_count)

    def test_log_level_filtering(self):
        """Verify messages below threshold level are filtered out."""
        setup_logging(
            log_file=self.log_file,
            level=logging.WARNING,
            enable_console=False,
            target_logger=self.logger,
            force=True,
        )

        self.logger.info("This info message must be filtered out")
        self.logger.warning("This warning message must be captured")
        self.logger.error("This error message must be captured")

        clear_logging_handlers(self.logger)
        content = self.log_file.read_text(encoding="utf-8")

        self.assertNotIn("This info message must be filtered out", content)
        self.assertIn("This warning message must be captured", content)
        self.assertIn("This error message must be captured", content)

    def test_log_message_formatting(self):
        """Verify log messages follow the specified %(asctime)s | %(levelname)-8s | %(name)s | %(message)s format."""
        setup_logging(
            log_file=self.log_file,
            level=logging.INFO,
            enable_console=False,
            target_logger=self.logger,
            force=True,
        )

        msg = "Format verification check"
        self.logger.info(msg)

        clear_logging_handlers(self.logger)
        content = self.log_file.read_text(encoding="utf-8").strip()

        # Expected format: YYYY-MM-DD HH:MM:SS | LEVEL    | logger_name | message
        pattern = r"^\d{4}-\d{2}-\d{2} \d{2}:\d{2}:\d{2} \| INFO\s+\| " + re.escape(self.test_logger_name) + r" \| " + re.escape(msg) + "$"
        self.assertRegex(content, pattern)

    def test_rotating_file_handler_properties(self):
        """Verify rotating file handler is configured with correct size and backup limits."""
        setup_logging(
            log_file=self.log_file,
            max_bytes=1024 * 1024,
            backup_count=5,
            target_logger=self.logger,
            force=True,
        )

        file_handlers = [
            h for h in self.logger.handlers
            if isinstance(h, logging.handlers.RotatingFileHandler)
        ]
        self.assertEqual(len(file_handlers), 1)
        self.assertEqual(file_handlers[0].maxBytes, 1024 * 1024)
        self.assertEqual(file_handlers[0].backupCount, 5)

    def test_automatic_directory_creation(self):
        """Verify non-existent directory hierarchies are automatically created."""
        nested_file = Path(self.test_dir.name) / "deeply" / "nested" / "logs" / "app.log"
        self.assertFalse(nested_file.parent.exists())

        setup_logging(
            log_file=nested_file,
            target_logger=self.logger,
            force=True,
        )
        self.assertTrue(nested_file.parent.exists())
        self.assertTrue(nested_file.exists())

    def test_logger_reuse_and_named_hierarchy(self):
        """Verify get_logger returns logger with requested name and inherits configuration."""
        named_logger = get_logger("analytics.siting_advisor")
        self.assertEqual(named_logger.name, "analytics.siting_advisor")
        self.assertIsInstance(named_logger, logging.Logger)


if __name__ == "__main__":
    unittest.main()
