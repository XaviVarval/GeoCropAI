from src.geocropai import GeoCropAI


def main() -> None:
    """Run the public training pipeline facade."""

    GeoCropAI().run_training_pipeline()


if __name__ == "__main__":
    main()
