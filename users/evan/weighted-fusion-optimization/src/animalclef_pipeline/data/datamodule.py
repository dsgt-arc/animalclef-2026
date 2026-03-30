from __future__ import annotations

from dataclasses import dataclass
import os
from typing import Any, Callable

import pandas as pd
from torch.utils.data import DataLoader


class _RowTransformImageDataset:
    def __init__(self, base_dataset: Any, row_transform: Callable[[Any, Any], Any]):
        self._base_dataset = base_dataset
        self._row_transform = row_transform

    def __len__(self) -> int:
        return len(self._base_dataset)

    def __getattr__(self, name: str) -> Any:
        return getattr(self._base_dataset, name)

    @property
    def transform(self) -> Any:
        return getattr(self._base_dataset, "transform", None)

    @transform.setter
    def transform(self, value: Any) -> None:
        setattr(self._base_dataset, "transform", value)

    def get_row_image(self, idx: int):
        data = self.metadata.iloc[idx]
        if self.root:
            img_path = os.path.join(self.root, data[self.col_path])
        else:
            img_path = data[self.col_path]
        image = self._base_dataset.get_image(img_path)
        return self._row_transform(data, image)

    def __getitem__(self, idx: int):
        image = self.get_row_image(idx)

        if self.transform:
            image = self.transform(image)

        if self.load_label:
            return image, self.labels[idx]
        return image


def make_image_dataset(
    metadata: pd.DataFrame,
    root: str,
    transform,
    load_label: bool = True,
    row_transform: Callable[[Any, Any], Any] | None = None,
):
    from wildlife_tools.data import ImageDataset

    base_dataset = ImageDataset(
        metadata=metadata,
        root=root,
        transform=transform,
        col_path="path",
        col_label="identity",
        load_label=load_label,
    )
    if row_transform is None:
        return base_dataset
    return _RowTransformImageDataset(base_dataset, row_transform=row_transform)


@dataclass
class ImageDataModule:
    root: str
    train_metadata: pd.DataFrame | None = None
    val_metadata: pd.DataFrame | None = None
    test_metadata: pd.DataFrame | None = None
    train_transform: object | None = None
    eval_transform: object | None = None
    load_label: bool = True

    def train_dataset(self):
        if self.train_metadata is None:
            raise ValueError("train_metadata is required for train_dataset()")
        return make_image_dataset(
            metadata=self.train_metadata,
            root=self.root,
            transform=self.train_transform,
            load_label=self.load_label,
        )

    def val_dataset(self):
        if self.val_metadata is None:
            raise ValueError("val_metadata is required for val_dataset()")
        return make_image_dataset(
            metadata=self.val_metadata,
            root=self.root,
            transform=self.eval_transform,
            load_label=self.load_label,
        )

    def test_dataset(self):
        if self.test_metadata is None:
            raise ValueError("test_metadata is required for test_dataset()")
        return make_image_dataset(
            metadata=self.test_metadata,
            root=self.root,
            transform=self.eval_transform,
            load_label=self.load_label,
        )

    def train_dataloader(
        self,
        batch_size: int,
        num_workers: int = 0,
        shuffle: bool = True,
        pin_memory: bool = False,
        drop_last: bool = False,
    ) -> DataLoader:
        return DataLoader(
            self.train_dataset(),
            batch_size=batch_size,
            num_workers=num_workers,
            shuffle=shuffle,
            pin_memory=pin_memory,
            drop_last=drop_last,
        )

    def val_dataloader(
        self,
        batch_size: int,
        num_workers: int = 0,
        pin_memory: bool = False,
    ) -> DataLoader:
        return DataLoader(
            self.val_dataset(),
            batch_size=batch_size,
            num_workers=num_workers,
            shuffle=False,
            pin_memory=pin_memory,
        )

    def test_dataloader(
        self,
        batch_size: int,
        num_workers: int = 0,
        pin_memory: bool = False,
    ) -> DataLoader:
        return DataLoader(
            self.test_dataset(),
            batch_size=batch_size,
            num_workers=num_workers,
            shuffle=False,
            pin_memory=pin_memory,
        )
