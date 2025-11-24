"""
File Classifier - Categorize files by type and purpose across technologies.

This module provides intelligent file classification to distinguish between
production code, tests, documentation, generated files, etc.
"""

import re
from pathlib import Path
from typing import List, Dict, Tuple
import logging

logger = logging.getLogger(__name__)


class FileCategory:
    """File category constants."""
    PRODUCTION = 'production_code'
    TEST = 'test_code'
    DOCUMENTATION = 'documentation'
    GENERATED = 'generated_code'
    VENDORED = 'vendored_code'
    INFRASTRUCTURE = 'infrastructure'
    CONFIG_TOOLING = 'config_tooling'
    CONFIG_CRITICAL = 'config_critical'
    EXAMPLE = 'example_code'
    BUILD = 'build_system'
    MIGRATION = 'database_migration'


class FileClassifier:
    """
    Classify files by type and purpose across multiple technologies.

    Helps distinguish between files that represent production risk vs
    files that have high maintenance but low production impact.
    """

    # Test file patterns
    TEST_PATTERNS = [
        # Python
        r'/tests?/',
        r'/test/',
        r'test_.*\.py$',
        r'.*_test\.py$',
        r'conftest\.py$',

        # JavaScript/TypeScript
        r'\.test\.(js|ts|jsx|tsx)$',
        r'\.spec\.(js|ts|jsx|tsx)$',
        r'/__tests__/',
        r'/e2e/',

        # Java
        r'Test\.java$',
        r'Tests\.java$',
        r'/src/test/',

        # Go
        r'_test\.go$',

        # Ruby
        r'_spec\.rb$',
        r'/spec/',

        # C/C++
        r'_test\.(c|cpp|cc|cxx)$',
        r'_unittest\.(c|cpp|cc|cxx)$',
        r'/test/',

        # C#
        r'Test\.cs$',
        r'Tests\.cs$',

        # PHP
        r'Test\.php$',
        r'/tests/',

        # Rust
        r'#\[cfg\(test\)\]',  # In-file pattern
    ]

    # Generated file patterns
    GENERATED_PATTERNS = [
        # Protocol Buffers
        r'\.pb\.go$',
        r'_pb2\.py$',
        r'\.pb\.(cc|h)$',
        r'\.pb\.js$',

        # gRPC
        r'_grpc\.pb\.go$',
        r'_grpc_pb2\.py$',

        # GraphQL
        r'__generated__',
        r'/generated/',

        # Thrift
        r'/gen-.*/',

        # Build artifacts
        r'\.min\.(js|css)$',
        r'\.bundle\.js$',
        r'\.chunk\.js$',

        # Type definitions (often generated)
        r'\.d\.ts$',

        # ORM/Database
        r'/migrations/.*_auto.*\.py$',

        # Swagger/OpenAPI
        r'swagger\.json$',
        r'openapi\.json$',
        r'.*_api\.py$',  # Generated API clients

        # Lexer/Parser generators
        r'\.(lex|yacc)\.c$',
        r'Parser\.java$',
        r'Lexer\.java$',
    ]

    # Documentation patterns
    DOCUMENTATION_PATTERNS = [
        r'\.(md|rst|txt|adoc)$',
        r'/docs?/',
        r'/documentation/',
        r'^README',
        r'^CHANGELOG',
        r'^LICENSE',
        r'^CONTRIBUTING',
        r'^AUTHORS',
        r'/man/',
        r'\.1$',  # Man pages
        r'/\.github/ISSUE_TEMPLATE/',
        r'/\.github/PULL_REQUEST_TEMPLATE/',
    ]

    # Vendored/Third-party patterns
    VENDORED_PATTERNS = [
        r'/vendor/',
        r'/third_party/',
        r'/external/',
        r'/node_modules/',
        r'/Pods/',
        r'/packages/',
        r'/lib/.*\.min\.js$',
    ]

    # Infrastructure patterns (HIGH RISK - separate category)
    INFRASTRUCTURE_PATTERNS = [
        r'Dockerfile',
        r'docker-compose\.(yml|yaml)$',
        r'/terraform/',
        r'\.tf$',
        r'/ansible/',
        r'\.yml$.*playbook',
        r'/k8s/',
        r'/kubernetes/',
        r'\.yaml$.*kind: (Deployment|Service|Pod)',
        r'/helm/',
        r'/\.github/workflows/',
        r'/\.gitlab-ci\.yml$',
        r'/\.circleci/',
        r'Jenkinsfile',
    ]

    # Tooling config (LOW RISK)
    TOOLING_CONFIG_PATTERNS = [
        r'\.(eslintrc|prettierrc|editorconfig)$',
        r'\.eslintrc\.(js|json|yml)$',
        r'tsconfig\.json$',
        r'jest\.config\.(js|ts)$',
        r'\.pylintrc$',
        r'\.flake8$',
        r'pyproject\.toml$',  # Can contain deps too, nuanced
        r'setup\.cfg$',
        r'\.coveragerc$',
        r'\.pre-commit-config\.yaml$',
        r'\.clang-format$',
    ]

    # Critical config (HIGH RISK)
    CRITICAL_CONFIG_PATTERNS = [
        r'package\.json$',
        r'package-lock\.json$',
        r'yarn\.lock$',
        r'requirements\.txt$',
        r'Pipfile$',
        r'Pipfile\.lock$',
        r'pom\.xml$',
        r'build\.gradle$',
        r'Cargo\.toml$',
        r'go\.mod$',
        r'composer\.json$',
        r'Gemfile$',
    ]

    # Example/Demo patterns
    EXAMPLE_PATTERNS = [
        r'/examples?/',
        r'/samples?/',
        r'/demo/',
        r'/demos/',
        r'/tutorials?/',
        r'/playground/',
        r'example\.(py|js|java|go|rs|rb)$',
    ]

    # Build system patterns
    BUILD_PATTERNS = [
        r'Makefile$',
        r'CMakeLists\.txt$',
        r'BUILD$',
        r'BUILD\.bazel$',
        r'\.bazelrc$',
        r'meson\.build$',
        r'SConstruct$',
        r'setup\.py$',
    ]

    # Database migration patterns
    MIGRATION_PATTERNS = [
        r'/migrations?/',
        r'/migrate/',
        r'/alembic/versions/',
        r'/db/migrate/',
        r'/database/migrations/',
        r'\d{3,4}_.*\.(sql|py|rb)$',  # Numbered migration files
        r'migration.*\.sql$',
    ]

    def __init__(self):
        """Initialize the classifier with compiled patterns."""
        self.test_regex = self._compile_patterns(self.TEST_PATTERNS)
        self.generated_regex = self._compile_patterns(self.GENERATED_PATTERNS)
        self.doc_regex = self._compile_patterns(self.DOCUMENTATION_PATTERNS)
        self.vendored_regex = self._compile_patterns(self.VENDORED_PATTERNS)
        self.infra_regex = self._compile_patterns(self.INFRASTRUCTURE_PATTERNS)
        self.tooling_regex = self._compile_patterns(self.TOOLING_CONFIG_PATTERNS)
        self.critical_regex = self._compile_patterns(self.CRITICAL_CONFIG_PATTERNS)
        self.example_regex = self._compile_patterns(self.EXAMPLE_PATTERNS)
        self.build_regex = self._compile_patterns(self.BUILD_PATTERNS)
        self.migration_regex = self._compile_patterns(self.MIGRATION_PATTERNS)

    def _compile_patterns(self, patterns: List[str]) -> re.Pattern:
        """Compile list of patterns into single regex."""
        combined = '|'.join(f'({p})' for p in patterns)
        return re.compile(combined, re.IGNORECASE)

    def classify(self, file_path: str) -> Tuple[str, str]:
        """
        Classify a file by its type and purpose.

        Args:
            file_path: Path to the file (relative or absolute)

        Returns:
            Tuple of (category, reason) where:
            - category: One of FileCategory constants
            - reason: Human-readable explanation
        """
        # Normalize path
        path = str(file_path).replace('\\', '/')

        # Check in priority order (some files could match multiple)

        # 1. Vendored code (highest priority - never user-maintained)
        if self.vendored_regex.search(path):
            return FileCategory.VENDORED, 'Third-party/vendored code'

        # 2. Generated code
        if self.generated_regex.search(path):
            return FileCategory.GENERATED, 'Auto-generated code'

        # 3. Test code
        if self.test_regex.search(path):
            return FileCategory.TEST, 'Test/spec file'

        # 4. Documentation
        if self.doc_regex.search(path):
            return FileCategory.DOCUMENTATION, 'Documentation file'

        # 5. Example/Demo code
        if self.example_regex.search(path):
            return FileCategory.EXAMPLE, 'Example/demo code'

        # 6. Infrastructure (high priority for risk)
        if self.infra_regex.search(path):
            return FileCategory.INFRASTRUCTURE, 'Infrastructure as Code'

        # 7. Database migrations
        if self.migration_regex.search(path):
            return FileCategory.MIGRATION, 'Database migration'

        # 8. Critical config
        if self.critical_regex.search(path):
            return FileCategory.CONFIG_CRITICAL, 'Critical configuration (dependencies/build)'

        # 9. Build system
        if self.build_regex.search(path):
            return FileCategory.BUILD, 'Build system file'

        # 10. Tooling config
        if self.tooling_regex.search(path):
            return FileCategory.CONFIG_TOOLING, 'Tooling configuration'

        # Default: Production code
        return FileCategory.PRODUCTION, 'Production code'

    def get_risk_profile(self, category: str) -> Dict[str, any]:
        """
        Get risk profile for a file category.

        Returns dict with:
        - include_in_report: Whether to include in production risk reports
        - risk_weight: Multiplier for risk score (0.0 to 1.5)
        - description: Human-readable description
        """
        profiles = {
            FileCategory.PRODUCTION: {
                'include_in_report': True,
                'risk_weight': 1.0,
                'description': 'Production code with standard risk assessment'
            },
            FileCategory.TEST: {
                'include_in_report': False,
                'risk_weight': 0.3,
                'description': 'Test code - high maintenance but low production risk'
            },
            FileCategory.DOCUMENTATION: {
                'include_in_report': False,
                'risk_weight': 0.1,
                'description': 'Documentation - low production risk'
            },
            FileCategory.GENERATED: {
                'include_in_report': False,
                'risk_weight': 0.0,
                'description': 'Generated code - no human maintenance'
            },
            FileCategory.VENDORED: {
                'include_in_report': False,
                'risk_weight': 0.0,
                'description': 'Third-party code - not maintained by team'
            },
            FileCategory.INFRASTRUCTURE: {
                'include_in_report': True,
                'risk_weight': 1.5,
                'description': 'Infrastructure as Code - CRITICAL production risk'
            },
            FileCategory.CONFIG_CRITICAL: {
                'include_in_report': True,
                'risk_weight': 1.2,
                'description': 'Critical configuration - high impact on production'
            },
            FileCategory.CONFIG_TOOLING: {
                'include_in_report': False,
                'risk_weight': 0.2,
                'description': 'Tooling configuration - low production risk'
            },
            FileCategory.EXAMPLE: {
                'include_in_report': False,
                'risk_weight': 0.1,
                'description': 'Example/demo code - not used in production'
            },
            FileCategory.BUILD: {
                'include_in_report': True,
                'risk_weight': 0.8,
                'description': 'Build system - moderate production risk'
            },
            FileCategory.MIGRATION: {
                'include_in_report': True,
                'risk_weight': 1.1,
                'description': 'Database migration - high risk but different profile'
            },
        }

        return profiles.get(category, profiles[FileCategory.PRODUCTION])


def filter_predictions(
    predictions,
    mode: str = 'production_risk',
    classifier: FileClassifier = None
):
    """
    Filter predictions based on file classification.

    Args:
        predictions: DataFrame with predictions (must have 'file' or 'module' column)
        mode: Filter mode
            - 'all': Include all files
            - 'production_risk': Only production-relevant files (default)
            - 'tests_only': Only test files
            - 'infrastructure_only': Only infrastructure files
        classifier: FileClassifier instance (creates new if None)

    Returns:
        Filtered DataFrame with added columns:
        - file_category: Category of the file
        - category_reason: Explanation for the category
        - included: Whether file is included based on mode
    """
    import pandas as pd

    if classifier is None:
        classifier = FileClassifier()

    # Work with copy
    df = predictions.copy()

    # Get file column (handle both 'file' and 'module')
    file_col = 'file' if 'file' in df.columns else 'module'

    # Classify all files
    classifications = df[file_col].apply(lambda x: classifier.classify(x))
    df['file_category'] = classifications.apply(lambda x: x[0])
    df['category_reason'] = classifications.apply(lambda x: x[1])

    # Apply filter based on mode
    if mode == 'all':
        df['included'] = True
    elif mode == 'production_risk':
        # Include production code, infrastructure, critical config, build, migrations
        include_categories = {
            FileCategory.PRODUCTION,
            FileCategory.INFRASTRUCTURE,
            FileCategory.CONFIG_CRITICAL,
            FileCategory.BUILD,
            FileCategory.MIGRATION,
        }
        df['included'] = df['file_category'].isin(include_categories)
    elif mode == 'tests_only':
        df['included'] = df['file_category'] == FileCategory.TEST
    elif mode == 'infrastructure_only':
        df['included'] = df['file_category'] == FileCategory.INFRASTRUCTURE
    else:
        logger.warning(f"Unknown filter mode: {mode}, using 'all'")
        df['included'] = True

    # Log statistics
    total = len(df)
    included = df['included'].sum()
    excluded = total - included

    logger.info(f"File classification results (mode: {mode}):")
    logger.info(f"  Total files: {total}")
    logger.info(f"  Included: {included} ({included/total*100:.1f}%)")
    logger.info(f"  Excluded: {excluded} ({excluded/total*100:.1f}%)")

    if excluded > 0:
        logger.info(f"  Excluded by category:")
        excluded_df = df[~df['included']]
        for cat, count in excluded_df['file_category'].value_counts().items():
            profile = classifier.get_risk_profile(cat)
            logger.info(f"    - {cat}: {count} files ({profile['description']})")

    return df


def get_filtered_predictions(
    predictions,
    mode: str = 'production_risk',
    return_excluded: bool = False
):
    """
    Get filtered predictions with option to also return excluded files.

    Args:
        predictions: DataFrame with predictions
        mode: Filter mode (see filter_predictions)
        return_excluded: If True, return tuple (included_df, excluded_df)

    Returns:
        Filtered DataFrame or tuple (included_df, excluded_df)
    """
    df = filter_predictions(predictions, mode=mode)

    included_df = df[df['included']].drop(columns=['included'])

    if return_excluded:
        excluded_df = df[~df['included']].drop(columns=['included'])
        return included_df, excluded_df

    return included_df
