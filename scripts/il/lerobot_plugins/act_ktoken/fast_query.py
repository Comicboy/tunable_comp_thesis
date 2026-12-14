"""Faster training on image datasets: the action-chunk query no longer decodes images (LeRobot 0.6.1).

Why (notes_real_setup.md 10.9, 10.17): our wrist datasets store the camera frames as images (lossless,
use_videos=False). For every training sample LeRobot's DatasetReader.get_item reads the current row
(one image decode, needed) and then the 50-step action chunk with DatasetReader._query_hf_dataset:

    torch.stack(self.hf_dataset[key][relative_indices])

datasets 4.x applies the dataset's transform (hf_transform_to_torch) to the WHOLE rows behind that
query, so the image column of the 50 future rows is decoded as well and thrown away: ~400 wasted
decodes per batch of 8. The k2_wrist runs spent 0.52 s per step loading data against 0.027 s of
training (15 h instead of ~1 h). Checked with datasets 4.8.5 (2026-12-13): ds["action"][50 indices]
decodes 50 images, ds.select_columns(["action"])[50 indices] decodes none and returns the same values.

What: every DatasetReader gets, as an instance attribute, a FastQuery that answers the same query from
a one-column view of the dataset per key (select_columns keeps the transform, so the values are the
same tensors). The instance attribute is used because the training DataLoader starts its workers with
"spawn": a patched class method would not reach the workers, an attribute of the reader travels with
the pickled dataset (unpickling imports this module, which is on PYTHONPATH as the plugin). Data only
changes speed; the batches are identical. Set ACT_KTOKEN_NO_FAST_QUERY=1 to switch it off.

apply() is called when the plugin package is imported (lerobot-train imports it, through
--policy.discover_packages_path, before it builds the dataset). Check on the lab PC:
scripts/il/fast_query_check.py (identical items, time per item with and without).
"""

from __future__ import annotations

import os
import warnings

_APPLIED = False


class FastQuery:
    """Callable replacing DatasetReader._query_hf_dataset on one reader instance (same signature, same result)."""

    def __init__(self, reader) -> None:
        self.reader = reader
        self._views: dict = {}
        self._for = None

    # the cached views are rebuilt in each worker, not pickled
    def __getstate__(self) -> dict:
        return {"reader": self.reader}

    def __setstate__(self, state: dict) -> None:
        self.reader = state["reader"]
        self._views, self._for = {}, None

    def _view(self, key: str):
        ds = self.reader.hf_dataset
        if self._for is not ds:                       # a reloaded dataset: new views
            self._views, self._for = {}, ds
        view = self._views.get(key)
        if view is None:
            view = self._views[key] = ds.select_columns([key])
        return view

    def __call__(self, query_indices: dict) -> dict:
        import torch

        r = self.reader
        result: dict = {}
        for key, q_idx in query_indices.items():
            if key in r._meta.video_keys:            # as the original: videos are decoded elsewhere
                continue
            rel = q_idx if r._absolute_to_relative_idx is None else [r._absolute_to_relative_idx[i] for i in q_idx]
            result[key] = torch.stack(self._view(key)[rel][key])
        return result


def apply(reader_cls=None) -> bool:
    """Give every DatasetReader created from now on a FastQuery. True if applied (or already)."""
    global _APPLIED
    if _APPLIED:
        return True
    if os.environ.get("ACT_KTOKEN_NO_FAST_QUERY"):
        return False
    if reader_cls is None:
        try:
            from lerobot.datasets.dataset_reader import DatasetReader as reader_cls
        except ImportError:
            warnings.warn("act_ktoken.fast_query: lerobot.datasets.dataset_reader.DatasetReader not found "
                          "(not LeRobot 0.6.1?); image datasets load at the normal (slow) speed")
            return False
    if not hasattr(reader_cls, "_query_hf_dataset"):
        warnings.warn("act_ktoken.fast_query: DatasetReader has no _query_hf_dataset; not applied")
        return False
    original_init = reader_cls.__init__

    def __init__(self, *args, **kwargs):
        original_init(self, *args, **kwargs)
        self._query_hf_dataset = FastQuery(self)

    __init__.__wrapped__ = original_init
    reader_cls.__init__ = __init__
    _APPLIED = True
    return True