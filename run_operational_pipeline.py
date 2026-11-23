"""Wrapper for the GeoCropAI operational pipeline."""

from src.geocropai import GeoCropAI


RUN_INFERENCE_STAGE = False


def main() -> None:
    """Run the operational pipeline facade."""

    GeoCropAI().run_operational_pipeline(
        run_inference_stage=RUN_INFERENCE_STAGE
    )


if __name__ == "__main__":
    main()
