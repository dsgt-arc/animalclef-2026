from __future__ import annotations

from dataclasses import dataclass

import pandas as pd
from torch.utils.data import DataLoader


def make_image_dataset(
    metadata: pd.DataFrame,
    root: str,
    transform,
    load_label: bool = True,
):
    from wildlife_tools.data import ImageDataset

    return ImageDataset(
        metadata=metadata,
        root=root,
        transform=transform,
        col_path="path",
        col_label="identity",
        load_label=load_label,
    )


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
