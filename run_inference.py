"""Wrapper for GeoCropAI operational inference."""

from src.geocropai import GeoCropAI


def main() -> None:
    """Run the operational inference facade."""

    GeoCropAI().run_inference()


if __name__ == "__main__":
    main()
