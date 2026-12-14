"""Allow ``python -m reedesolomon`` as an alias for the CLI."""
from .cli import main

if __name__ == "__main__":
    raise SystemExit(main())
