# Contributing to machine-learning-projects

Thank you for your interest in contributing! This project is an end-to-end ML project template with DVC, Docker, and CI/CD.

## Getting Started

### Prerequisites

- Python 3.11+
- Docker
- DVC (`pip install dvc`)
- Git

### Development Setup

```bash
# Clone the repo
git clone https://github.com/meetzala/machine-learning-projects.git
cd machine-learning-projects

# Create virtual environment
python -m venv venv
source venv/bin/activate  # Windows: venv\Scripts\activate

# Install dependencies
pip install -r requirements.txt
pip install -e .  # Install package in development mode

# Install pre-commit hooks
pre-commit install
```

## Project Structure

```
machine-learning-projects/
├── .github/workflows/       # CI/CD pipelines
├── .dvc/                    # DVC configuration
├── artifacts/               # DVC-tracked artifacts (data, models)
├── logs/                    # Training/experiment logs
├── python_boilerplate/      # Reusable boilerplate code
├── src/mlprojects/          # Main source code
│   ├── components/          # Pipeline components
│   ├── config/              # Configuration management
│   ├── constants/           # Constants & enums
│   ├── entity/              # Data classes
│   ├── pipeline/            # ML pipelines
│   └── utils/               # Utilities
├── tests/                   # Unit & integration tests
├── app.py                   # Entry point (Streamlit/FastAPI)
├── template.py              # Project template generator
├── Dockerfile               # Container definition
├── dvc.yaml                 # DVC pipeline definition
├── params.yaml              # Pipeline parameters
├── requirements.txt         # Dependencies
└── setup.py                 # Package setup
```

## How to Contribute

### 1. Reporting Issues

- Use the [issue tracker](https://github.com/meetzala/machine-learning-projects/issues)
- Check for existing issues first
- Use the appropriate template (Bug Report, Feature Request, Documentation)
- Provide minimal reproduction steps

### 2. Submitting Changes

1. **Fork** the repository
2. **Create a branch** from `main`:
   ```bash
   git checkout -b feature/your-feature-name
   # or
   git checkout -b fix/your-bug-fix
   ```
3. **Make your changes** following the coding standards below
4. **Run tests & linting** locally:
   ```bash
   ruff check .
   black --check .
   pytest -v
   ```
5. **Commit** with conventional commit messages:
   ```bash
   git commit -m "feat: add new pipeline component for data validation"
   # Types: feat, fix, docs, style, refactor, test, chore
   ```
6. **Push** and open a **Pull Request**

### 3. Pull Request Guidelines

- Keep PRs focused — one feature/fix per PR
- Update documentation if you change functionality
- Add tests for new features
- Ensure CI passes
- Link related issues: `Closes #123`

## Coding Standards

### Python Style

- **Formatter**: Black (line length: 88)
- **Linter**: Ruff (replaces flake8, isort, etc.)
- **Type hints**: Required for public functions
- **Docstrings**: Google style for modules, classes, functions

```bash
# Format code
black .

# Check linting
ruff check .

# Auto-fix linting issues
ruff check --fix .
```

### Commit Messages

Follow [Conventional Commits](https://www.conventionalcommits.org/):

```
<type>[optional scope]: <description>

[optional body]

[optional footer(s)]
```

Examples:
- `feat(data): add CSV validation component`
- `fix(pipeline): handle missing values in preprocessing`
- `docs: update Docker deployment guide`
- `refactor(config): simplify YAML parsing`

### DVC Pipeline Changes

When modifying `dvc.yaml` or `params.yaml`:

1. Test the pipeline locally: `dvc repro`
2. Ensure outputs are reproducible
3. Update `.dvcignore` if new artifact types are added
4. Document parameter changes in PR description

### Docker Changes

- Keep `Dockerfile` optimized (multi-stage, layer caching)
- Test build locally: `docker build -t ml-project .`
- Update `.dockerignore` for new exclusions

## Testing

```bash
# Run all tests
pytest -v

# Run with coverage
pytest --cov=src/mlprojects --cov-report=html

# Run specific test file
pytest tests/test_pipeline.py -v
```

## Documentation

- Update `README.md` for user-facing changes
- Add docstrings to new public APIs
- Update `docs/` if applicable (future)

## Release Process

1. Version bump in `setup.py` / `pyproject.toml`
2. Update `CHANGELOG.md`
3. Create git tag: `git tag v1.2.0`
4. Push tag: `git push origin v1.2.0`
5. GitHub Actions builds & publishes to PyPI (configured separately)

## Code of Conduct

This project follows the [Contributor Covenant Code of Conduct](https://www.contributor-covenant.org/version/2/1/code_of_conduct/). By participating, you agree to uphold this code.

## Questions?

Open a [Discussion](https://github.com/meetzala/machine-learning-projects/discussions) or [Issue](https://github.com/meetzala/machine-learning-projects/issues) — we're happy to help!