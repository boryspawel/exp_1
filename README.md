# experiments-lab

This repository is the `experiments-lab` project. PRE-00 is the canonical experimental contract and is located at [`docs/pretest/specification.md`](docs/pretest/specification.md).

The current implementation stage is static Docker Compose isolation.

## Container workflow

Docker Engine with Docker Compose v2 is required for the canonical workflow.

Build the validation image:

```sh
docker compose build check
```

Run the canonical validation:

```sh
docker compose run --rm check
```

Open an isolated interactive shell:

```sh
docker compose --profile dev run --rm shell
```

Clean up Compose resources:

```sh
docker compose down --remove-orphans
```

Normal runtime services have no network access. Later tasks should validate through Docker Compose unless a task explicitly requires another execution path.

## Host Python diagnostic fallback

Host Python is a secondary diagnostic path only:

```sh
python3 --version
python3 -m compileall -q src tests
PYTHONPATH=src python3 -m unittest discover -s tests -p "test_*.py"
```
