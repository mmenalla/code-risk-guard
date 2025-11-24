"""
Type Safety Analyzer - Detect loose typing patterns in TypeScript/JavaScript

This module analyzes TypeScript files to detect type safety issues that
correlate with maintenance risk.
"""
import re
import logging
from pathlib import Path
from typing import Dict

logger = logging.getLogger(__name__)


class TypeSafetyAnalyzer:
    """
    Analyze TypeScript files for type safety indicators.

    Loose typing patterns (like 'any' types) are red flags for:
    - Runtime errors
    - Refactoring difficulty
    - Higher maintenance burden
    """

    # Patterns that indicate loose typing
    ANY_TYPE_PATTERNS = [
        r'\:\s*any\b',           # : any
        r'<any>',                 # <any>
        r'as\s+any\b',           # as any
        r'@ts-ignore',            # @ts-ignore
        r'@ts-expect-error',      # @ts-expect-error
        r'@ts-nocheck',           # @ts-nocheck
    ]

    def __init__(self):
        """Initialize type safety analyzer with compiled patterns."""
        self._any_patterns = [re.compile(pattern) for pattern in self.ANY_TYPE_PATTERNS]

    def analyze_file(self, file_path: str) -> Dict[str, float]:
        """
        Analyze a TypeScript file for type safety.

        Args:
            file_path: Path to the file

        Returns:
            Dict with:
            - type_safety_score (0-1, higher is better)
            - any_type_count (number of 'any' patterns found)
            - any_type_density (any patterns per 100 LOC)
        """
        if not file_path.endswith(('.ts', '.tsx')):
            # Non-TypeScript files get perfect score
            return {
                'type_safety_score': 1.0,
                'any_type_count': 0,
                'any_type_density': 0.0
            }

        try:
            with open(file_path, 'r', encoding='utf-8', errors='ignore') as f:
                content = f.read()

            # Count total lines
            lines = content.split('\n')
            total_lines = len([l for l in lines if l.strip()])

            if total_lines == 0:
                return {
                    'type_safety_score': 1.0,
                    'any_type_count': 0,
                    'any_type_density': 0.0
                }

            # Count loose typing patterns
            any_count = 0
            for pattern in self._any_patterns:
                any_count += len(pattern.findall(content))

            # Calculate density (per 100 LOC)
            any_type_density = (any_count / total_lines) * 100 if total_lines > 0 else 0

            # Calculate score (penalize heavily for any types)
            # 1.0 = perfect (no any types)
            # 0.0 = terrible (>10% of lines have any types)
            penalty = min(any_type_density / 10.0, 1.0)
            type_safety_score = 1.0 - penalty

            return {
                'type_safety_score': type_safety_score,
                'any_type_count': any_count,
                'any_type_density': any_type_density
            }

        except Exception as e:
            logger.debug(f"Error analyzing type safety for {file_path}: {e}")
            # Default to medium if analysis fails
            return {
                'type_safety_score': 0.5,
                'any_type_count': 0,
                'any_type_density': 0.0
            }
