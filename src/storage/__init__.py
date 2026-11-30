"""
Storage abstraction package for the Innovation Ecosystem Analytics platform.
Provides protocol interfaces and backend implementations for research data access.
"""

from src.storage.interface import DataRepository
from src.storage.filesystem import FileSystemDataRepository

__all__ = [
    "DataRepository",
    "FileSystemDataRepository",
]
