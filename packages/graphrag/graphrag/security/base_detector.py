"""
Base interface for SecurityGraphRAG security detectors.
"""

from abc import ABC, abstractmethod
from typing import List

from .models import SecurityFinding


class BaseDetector(ABC):
    """
    Abstract base class for all SecurityGraphRAG detectors.

    Every security detector must implement the scan method and
    return a list of SecurityFinding objects.
    """

    @abstractmethod
    def scan(self, text: str) -> List[SecurityFinding]:
        """
        Scan text for security issues.

        Parameters
        ----------
        text : str
            Input text to scan.

        Returns
        -------
        List[SecurityFinding]
            Security findings detected in the text.
        """
        raise NotImplementedError