from pathlib import Path
from typing import List, Optional

import pandas as pd
from rdkit import Chem
import torch
from jsonargparse import CLI
from lightning.fabric.utilities.types import _PATH
from lightning.pytorch.cli import instantiate_module
from torch.utils.data import DataLoader

from chebai.models.base import ChebaiBaseNet
from chebai.preprocessing.datasets.base import XYBaseDataModule, _DynamicDataset


class Predictor:
    def __init__(
        self,
        checkpoint_path: _PATH,
        batch_size: Optional[int] = None,
        compile_model: bool = True,
    ) -> None:
        """Initializes the Predictor with a model loaded from the checkpoint.

        Args:
            checkpoint_path: Path to the model checkpoint.
            batch_size: Optional batch size for the DataLoader. If not provided,
                the default from the datamodule will be used.
            compile_model: Whether to compile the model using torch.compile. Default is True.
        """
        self.device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
        ckpt_file = torch.load(
            checkpoint_path, map_location=self.device, weights_only=False
        )
        assert (
            "_class_path" in ckpt_file["datamodule_hyper_parameters"]
            and "_class_path" in ckpt_file["hyper_parameters"]
        ), (
            "Datamodule and Model hyperparameters must include a '_class_path' key.\n"
            "Hence, either the checkpoint is corrupted or "
            "it was not saved properly with latest lightning version"
        )

        print("-" * 50)
        print(f"Using device: {self.device}")
        print(f"For Loaded checkpoint from: {checkpoint_path}")
        print("Below are the modules loaded from the checkpoint:")

        self._evaluation_data = ckpt_file.get("evaluation_data")
        self._dm_hparams = dict(ckpt_file["datamodule_hyper_parameters"])
        self._dm_hparams.pop("splits_file_path", None)
        self._dm_hparams.pop("augment_smiles", None)
        self._dm_hparams.pop("aug_smiles_variations", None)
        self._dm_hparams.pop("_instantiator", None)
        self._dm: XYBaseDataModule = instantiate_module(
            XYBaseDataModule, self._dm_hparams
        )
        if batch_size is not None and int(batch_size) > 0:
            self._dm.batch_size = int(batch_size)
        print("*" * 10, f"Loaded datamodule class: {self._dm.__class__.__name__}")

        self._model_hparams = ckpt_file["hyper_parameters"]
        self._model_hparams.pop("_instantiator", None)
        self._model_hparams.pop("classes_txt_file_path", None)
        try:
            self._model = ChebaiBaseNet.load_from_checkpoint(
                checkpoint_path,
                map_location=self.device,
            )
        except Exception:
            # models trained on a pretrained checkpoint have an additional path argument that we need to set to None
            self._model = ChebaiBaseNet.load_from_checkpoint(
                checkpoint_path,
                map_location=self.device,
                pretrained_checkpoint=None,
            )
        assert (
            isinstance(self._model, ChebaiBaseNet)
            and type(self._model) is not ChebaiBaseNet
        ), (
            f"Loaded model must be a subclass of ChebaiBaseNet, not ChebaiBaseNet itself. "
            f"Got {type(self._model).__name__}."
        )
        self._model.to(self.device)
        print("*" * 10, f"Loaded model class: {self._model.__class__.__name__}")

        self._classification_labels: list = ckpt_file.get("classification_labels")
        if self._classification_labels is None:
            raise KeyError(
                "The checkpoint does not contain 'classification_labels'. "
                "Make sure the checkpoint is compatible with python-chebai version 1.2.1 or later."
                "See the migration script in `chebai.preprocessing.migration.migrate_checkpoints` for more details."
            )

        print(f"Loaded {len(self._classification_labels)} classification labels.")
        assert len(self._classification_labels) > 0, (
            "Classification labels list is empty."
        )
        assert len(self._classification_labels) == self._model.out_dim, (
            f"Number of class labels ({len(self._classification_labels)}) does not match "
            f"the model output dimension ({self._model.out_dim})."
        )

        if compile_model:
            self._model = torch.compile(self._model)  # type: ignore
        self._model.eval()
        print("-" * 50)

    def evaluation_dataloader(
        self,
        partition: str = "test",
        processed_run_dir: Optional[_PATH] = None,
        splits_file_path: Optional[_PATH] = None,
    ) -> DataLoader:
        """Load the original dynamic split from a training run.

        For older checkpoints, or after moving data, provide the directory containing
        the run's classes.txt, splits.csv, and reader-specific data.pt. If training
        used an external splits CSV, provide that file separately.
        """
        if partition not in ("test", "validation", "train"):
            raise ValueError(f"Unknown evaluation partition: {partition}")
        if not isinstance(self._dm, _DynamicDataset):
            raise TypeError("Evaluation of saved runs requires a dynamic dataset.")

        metadata = self._evaluation_data or {}
        saved_run = metadata.get("processed_run_dir")
        run = processed_run_dir if processed_run_dir is not None else saved_run
        if run is None:
            raise ValueError(
                "This checkpoint does not record its processed training run. "
                "Provide processed_run_dir pointing to the original run directory."
            )
        run_dir = Path(run).resolve()
        if not run_dir.is_dir():
            raise FileNotFoundError(
                f"Processed training run not found: {run_dir}. "
                "Copy the original run directory or provide processed_run_dir."
            )

        saved_splits = metadata.get("splits_file_path")
        if splits_file_path is not None:
            split_path = Path(splits_file_path)
        elif processed_run_dir is None and saved_splits:
            split_path = Path(saved_splits)
        elif saved_splits and not metadata.get("splits_in_run", False):
            raise ValueError(
                "Training used an external splits file. Provide splits_file_path "
                "for the original splits CSV."
            )
        else:
            split_path = run_dir / "splits.csv"
        split_path = split_path.resolve()
        validated_splits = self._dm._validate_splits_file_path(str(split_path))

        # An absolute run directory overrides the normal base directory in os.path.join.
        previous_run = self._dm._processed_run_dir
        self._dm._processed_run_dir = str(run_dir)
        try:
            data_path = (
                Path(self._dm.processed_dir)
                / self._dm.processed_file_names_dict["data"]
            )
            if not data_path.is_file():
                raise FileNotFoundError(
                    f"Processed data not found: {data_path}. Use the original run "
                    "and the same reader/tokenizer as training."
                )
            if hasattr(self._dm, "classes_txt_file_path"):
                classes_path = Path(self._dm.classes_txt_file_path)
                if not classes_path.is_file():
                    raise FileNotFoundError(
                        f"Training classes not found: {classes_path}"
                    )
                with classes_path.open() as classes_file:
                    classes = [line.strip() for line in classes_file]
                if classes != self._classification_labels:
                    raise ValueError(
                        f"Class labels in {classes_path} do not match the checkpoint."
                    )
        except (OSError, ValueError):
            self._dm._processed_run_dir = previous_run
            raise

        self._dm.splits_file_path = validated_splits
        self._dm._dynamic_df_train = None
        self._dm._dynamic_df_val = None
        self._dm._dynamic_df_test = None
        loader = self._dm.dataloader(partition, shuffle=False)
        split_df = pd.read_csv(split_path, dtype={"id": str})
        expected_ids = set(split_df.loc[split_df["split"] == partition, "id"])
        actual_ids = {str(row["ident"]) for row in loader.dataset}
        missing_ids = expected_ids - actual_ids
        if missing_ids:
            raise ValueError(
                f"{len(missing_ids)} {partition} IDs from {split_path} are missing "
                "from the loaded data. Check that the run and split match."
            )
        if not actual_ids:
            raise ValueError(f"The {partition} split is empty in {split_path}.")
        return loader

    @torch.inference_mode()
    def evaluate_predictions(
        self,
        partition: str = "test",
        processed_run_dir: Optional[_PATH] = None,
        splits_file_path: Optional[_PATH] = None,
    ) -> tuple[torch.Tensor, torch.Tensor]:
        """Return predictions and labels on CPU for the original training split."""
        loader = self.evaluation_dataloader(
            partition, processed_run_dir, splits_file_path
        )
        predictions, labels = [], []
        for batch_idx, batch in enumerate(loader):
            result = self._model.predict_step(batch, batch_idx)
            predictions.append(result["preds"].cpu())
            labels.append(result["labels"].cpu())
        return torch.cat(predictions), torch.cat(labels)

    def predict_from_file(
        self,
        file_path: _PATH,
        save_to: _PATH = "predictions.csv",
    ) -> None:
        """
        Loads a model from a checkpoint and makes predictions on input data from a file.

        Args:
            file_path: Path to the input file containing SMILES / InChI strings.
            save_to: Path to save the predictions CSV file.
        """
        with open(file_path, "r") as input:
            input_strings = [inp.strip() for inp in input.readlines()]

        preds: list[torch.Tensor | None] = self.predict_molecules(
            molecules=input_strings
        )
        if all(pred is None for pred in preds):
            print("No valid predictions were made. (All predictions are None.)")
            return

        num_of_cols = len(self._classification_labels)
        rows = [
            pred.tolist() if pred is not None else [None] * num_of_cols
            for pred in preds
        ]
        predictions_df = pd.DataFrame(
            rows, columns=self._classification_labels, index=input_strings
        )

        predictions_df.to_csv(save_to)
        print(f"Predictions saved to: {save_to}")

    @torch.inference_mode()
    def predict_molecules(
        self,
        molecules: List[str | Chem.Mol],
    ) -> list[torch.Tensor | None]:
        """
        Predicts the output for a list of molecules using the model.

        Args:
            molecules: A list of SMILES / InChI strings or RDKit molecule objects.

        Returns:
            A tensor containing the predictions.
        """
        # For certain data prediction pipelines, we may need model hyperparameters
        pred_dl, valid_indices = self._dm.predict_dataloader(
            molecule_list=molecules, model_hparams=self._model_hparams
        )
        if valid_indices is None or len(valid_indices) == 0:
            return [None] * len(molecules)

        preds = []
        for batch_idx, batch in enumerate(pred_dl):
            # For certain model prediction pipelines, we may need data module hyperparameters
            result = self._model.predict_step(
                batch, batch_idx, dm_hparams=self._dm_hparams
            )
            preds.append(result["preds"])
        preds = torch.cat(preds)

        # Initialize output with None
        output: list[torch.Tensor | None] = [None] * len(molecules)

        # Scatter predictions back
        for pred, idx in zip(preds, valid_indices):
            output[idx] = pred

        return output


class MainPredictor:
    @staticmethod
    def predict_from_file(
        checkpoint_path: _PATH,
        file_path: _PATH,
        save_to: _PATH = "predictions.csv",
        batch_size: Optional[int] = None,
    ) -> None:
        predictor = Predictor(checkpoint_path, batch_size)
        predictor.predict_from_file(
            file_path,
            save_to,
        )

    @staticmethod
    def predict(
        checkpoint_path: _PATH,
        molecules: List[str | Chem.Mol],
        batch_size: Optional[int] = None,
    ) -> list[torch.Tensor | None]:
        predictor = Predictor(checkpoint_path, batch_size)
        return predictor.predict_molecules(molecules=molecules)


if __name__ == "__main__":
    # python chebai/result/prediction.py  predict_from_file --help
    # python chebai/result/prediction.py  predict --help
    CLI(MainPredictor, as_positional=False)
