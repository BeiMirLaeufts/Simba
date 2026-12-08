"""Einstieg: python -m trainer (docs/08_SCHNITTSTELLEN.md)."""
import sys

from trainer.app import main

if __name__ == "__main__":
    try:
        sys.exit(main())
    except KeyboardInterrupt:
        sys.exit(130)
