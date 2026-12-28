# Contributing to ML Project

Thank you for your interest in contributing! This document provides guidelines for contributing to the project.

## Table of Contents

- [Code of Conduct](#code-of-conduct)
- [Getting Started](#getting-started)
- [Development Workflow](#development-workflow)
- [Code Standards](#code-standards)
- [Testing](#testing)
- [Documentation](#documentation)
- [Pull Request Process](#pull-request-process)
- [Release Process](#release-process)

---

## Code of Conduct

This project follows the [Contributor Covenant Code of Conduct](https://www.contributor-covenant.org/version/2/1/code_of_conduct/). By participating, you agree to uphold this code.

---

## Getting Started

### Prerequisites

- Python 3.11+
- Docker & Docker Compose
- DVC (`pip install dvc`)
- Git
- (Optional) k6 for load testing

### Local Setup

```bash
# 1. Fork and clone
git clone https://github.com/meetzala/machine-learning-projects.git
cd machine-learning-projects

# 2. Create virtual environment
python -m venv venv
source venv/bin/activate  # Windows: venv\Scripts\activate

# 3. Install dependencies
pip install -r requirements.txt
pip install -e .  # Install in development mode

# 4. Install pre-commit hooks
pre-commit install

# 5. Start local stack
docker-compose up -d

# 6. Run tests to verify
pytest tests/ -v
```

---

## Development Workflow

### Branch Naming

| Type | Prefix | Example |
|------|--------|---------|
| Feature | `feature/` | `feature/add-xgboost-support` |
| Bug Fix | `fix/` | `fix/preprocessor-save-error` |
| Documentation | `docs/` | `docs/update-readme` |
| Refactor | `refactor/` | `refactor/pipeline-config` |
| Chore | `chore/` | `chore/update-dependencies` |

### Commit Messages

Follow [Conventional Commits](https://www.conventionalcommits.org/):

```
<type>[scope]: <description>

[optional body]

[optional footer]
```

Types: `feat`, `fix`, `docs`, `style`, `refactor`, `test`, `chore`, `perf`

Examples:
```
feat(trainer): add XGBoost support with MLflow autologging
fix(preprocessor): handle unseen categories in OneHotEncoder
docs(readme): add architecture diagrams and limitations section
refactor(pipeline): extract config to params.yaml
```

---

## Code Standards

### Python Style

- **Formatter**: Black (line length: 88)
- **Linter**: Ruff (replaces flake8, isort, pyupgrade)
- **Type Hints**: Required for public functions (use `mypy` for checking)
- **Docstrings**: Google style for modules, classes, functions

```bash
# Format code
black src/ tests/

# Check linting
ruff check src/ tests/

# Auto-fix linting issues
ruff check --fix src/ tests/

# Type checking
mypy src/
```

### Project Structure

```
src/mlprojects/
├── components/       # Pipeline components (single responsibility)
├── pipelines/        # Pipeline orchestration
├── serving/          # Model serving API
├── config/           # Configuration management
├── utils/            # Shared utilities
└── exception.py / logger.py
```

### Adding New Components

1. Create component in `src/mlprojects/components/`
2. Add config dataclass in same file
3. Export in `components/__init__.py`
4. Add stage to `dvc.yaml` if needed
5. Add parameters to `params.yaml`
6. Write unit tests in `tests/components/`

---

## Testing

### Running Tests

```bash
# All tests with coverage
pytest tests/ -v --cov=src/mlprojects --cov-report=html --cov-report=term-missing

# Specific test file
pytest tests/components/test_data_validation.py -v

# Unit tests only (fast)
pytest tests/unit/ -v

# Integration tests (requires docker-compose up)
pytest tests/integration/ -v
```

### Test Structure

```
tests/
├── unit/
│   ├── components/
│   ├── pipelines/
│   ├── serving/
│   └── utils/
├── integration/
│   ├── test_full_pipeline.py
│   └── test_api.py
├── fixtures/
│   └── sample_data.csv
└── conftest.py
```

### Writing Tests

```python
# tests/components/test_data_validation.py
import pytest
import pandas as pd
import numpy as np
from mlprojects.components.data_validation import DataValidation, DataValidationConfig


class TestDataValidation:
    @pytest.fixture
    def sample_data(self):
        df = pd.DataFrame({
            "feature_1": np.random.randn(100),
            "feature_2": np.random.choice(["A", "B", "C"], 100),
            "target": np.random.randint(0, 2, 100)
        })
        return df

    def test_missing_values_detection(self, sample_data):
        # Add missing values
        sample_data.loc[0:10, "feature_1"] = np.nan

        validator = DataValidation(DataValidationConfig(missing_threshold=0.05))
        result = validator._check_missing_values(sample_data, sample_data)

        assert not result["passed"]
        assert "feature_1" in result["train_high_missing"]
```

---

## Documentation

### Required Documentation

- **Code**: Docstrings for all public classes/functions
- **Architecture**: Update `docs/architecture/system-design.md` for structural changes
- **ADRs**: Create new ADR in `docs/decisions/adr/` for architectural decisions
- **README**: Update if user-facing features change
- **Changelog**: Add entry to `CHANGELOG.md` (follow [Keep a Changelog](https://keepachangelog.com/))

### Diagram Updates

- C4 diagrams in `docs/architecture/system-design.md` (Mermaid syntax)
- Update when adding/removing components or changing data flows

---

## Pull Request Process

### Before Submitting

1. **Run all checks locally**:
   ```bash
   ruff check src/ tests/
   black --check src/ tests/
   mypy src/
   pytest tests/ -v --cov=src/mlprojects
   ```

2. **Update documentation** if needed

3. **Add tests** for new functionality

4. **Write clear commit messages** (see [Commit Messages](#commit-messages))

### PR Template

```markdown
## Description
Brief description of changes.

## Type of Change
- [ ] Bug fix
- [ ] New feature
- [ ] Breaking change
- [ ] Documentation update
- [ ] Refactor

## Testing
- [ ] Unit tests pass
- [ ] Integration tests pass
- [ ] Manual testing done (describe)

## Checklist
- [ ] Code follows style guidelines
- [ ] Self-review completed
- [ ] Documentation updated
- [ ] Tests added/updated
- [ ] No breaking changes (or documented)
```

### Review Process

1. At least 1 approval required
2. All CI checks must pass
3. No merge conflicts
4. Squash commits on merge

---

## Release Process

### Versioning

Follow [Semantic Versioning](https://semver.org/):
- **MAJOR**: Breaking API changes
- **MINOR**: New features (backward compatible)
- **PATCH**: Bug fixes (backward compatible)

### Release Steps

1. Update version in `src/mlprojects/__init__.py`
2. Update `CHANGELOG.md`
3. Create release PR: `chore: release vX.Y.Z`
4. After merge, create GitHub release with tag `vX.Y.Z`
5. GitHub Actions builds and publishes Docker image
6. Update documentation if needed

### Docker Images

Images are pushed to GitHub Container Registry:
- `ghcr.io/meetzala/machine-learning-projects:latest`
- `ghcr.io/meetzala/machine-learning-projects:vX.Y.Z`
- `ghcr.io/meetzala/machine-learning-projects:vX.Y` (minor tag)

---

## Getting Help

- **Questions**: Open a [Discussion](https://github.com/meetzala/machine-learning-projects/discussions)
- **Bugs**: Open an [Issue](https://github.com/meetzala/machine-learning-projects/issues)
- **Security**: Email security@meetzala.example.com

---

Thank you for contributing! 🚀