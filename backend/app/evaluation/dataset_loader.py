from pathlib import Path

from app.evaluation.dataset_models import EvaluationDataset


class EvaluationDatasetError(ValueError):
    pass


class EvaluationDatasetLoader:
    MAX_DATASET_BYTES = 10 * 1024 * 1024

    def load(self, path: str | Path) -> EvaluationDataset:
        path = Path(path)

        if not path.is_file():
            raise EvaluationDatasetError("Dataset file does not exist.")

        if path.suffix.lower() != ".json":
            raise EvaluationDatasetError("Dataset must be a JSON file.")

        try:
            with path.open("rb") as file:
                content = file.read(self.MAX_DATASET_BYTES + 1)

            if len(content) > self.MAX_DATASET_BYTES:
                raise EvaluationDatasetError("Dataset exceeds size limit.")

            return EvaluationDataset.model_validate_json(content)

        except EvaluationDatasetError:
            raise

        except (OSError, ValueError) as exc:
            raise EvaluationDatasetError(
                "Unable to load or validate evaluation dataset."
            ) from exc
