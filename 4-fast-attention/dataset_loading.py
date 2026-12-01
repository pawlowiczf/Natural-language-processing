import os

os.environ["TOKENIZERS_PARALLELISM"] = "false"

import random
from itertools import chain

import numpy as np
import torch
from datasets import DatasetDict, load_dataset, load_from_disk
from torch.utils.data import DataLoader
from transformers import AutoTokenizer, PreTrainedTokenizerBase, default_data_collator

SEED = 42
DATA_DIR = "./data"


def seed_worker(worker_id: int) -> None:
    worker_seed = torch.initial_seed() % 2**32
    np.random.seed(worker_seed)
    random.seed(worker_seed)


def load_wikitext(
    tokenizer: PreTrainedTokenizerBase, block_size: int, num_proc: int = 4
) -> DatasetDict:
    """
    Loads WikiText-103 tokenized and packed into fixed-length blocks.
    The processed dataset is cached in DATA_DIR and reused on later calls.

    Args:
        tokenizer: Tokenizer used to convert text into token ids.
        block_size: Number of tokens in every block.
        num_proc: Number of processes used for filtering and mapping.

    Returns:
        A DatasetDict with the train, validation and test splits. Each row holds
        the columns input_ids and labels, both of length block_size.
    """
    # Frozen data shared by all experiments.
    cache_dir = os.path.join(DATA_DIR, f"wikitext103_raw_{block_size}")
    if os.path.isdir(cache_dir):
        return load_from_disk(cache_dir)

    ds = load_dataset("Salesforce/wikitext", "wikitext-103-raw-v1")

    # Batched filter is much faster than a per-row filter.
    ds = ds.filter(
        lambda b: [len(t.strip()) > 0 for t in b["text"]],
        batched=True,
        num_proc=num_proc,
    )

    # Text to token ids (no padding, no truncation).
    ds = ds.map(
        lambda b: tokenizer(b["text"], return_attention_mask=False),
        batched=True,
        num_proc=num_proc,
        remove_columns=["text"],
    )

    def group_texts(batch: dict[str, list]) -> dict[str, list]:
        ids = list(chain.from_iterable(batch["input_ids"]))

        # Drop incomplete tail.
        n = (len(ids) // block_size) * block_size
        blocks = [ids[i : i + block_size] for i in range(0, n, block_size)]
        return {"input_ids": blocks, "labels": [b.copy() for b in blocks]}

    ds = ds.map(group_texts, batched=True, num_proc=num_proc)
    ds.save_to_disk(cache_dir)
    return ds


def wikitext_data(
    batch_size: int = 64,
    block_size: int = 1024,
    tokenizer_name: str = "gpt2",
    num_workers: int = 2,
) -> tuple[DataLoader, DataLoader, DataLoader, PreTrainedTokenizerBase]:
    """
    Builds the train, validation and test loaders for language modeling on WikiText-103.
    The train loader shuffles with a fixed seed, so every experiment sees the same batch order.

    Args:
        batch_size: Number of blocks in a batch.
        block_size: Number of tokens in every block.
        tokenizer_name: Name of the pretrained tokenizer on the Hugging Face Hub.
        num_workers: Number of DataLoader worker processes.

    Returns:
        A tuple (dl_train, dl_val, dl_test, tokenizer).
    """
    tokenizer = AutoTokenizer.from_pretrained(tokenizer_name)
    ds = load_wikitext(tokenizer, block_size)

    g = torch.Generator()

    # Same batch order in every experiment.
    g.manual_seed(SEED)

    def make_loader(split: str, train: bool) -> DataLoader:
        return DataLoader(
            ds[split].with_format("torch"),
            batch_size=batch_size,
            shuffle=train,
            drop_last=train,
            generator=g if train else None,
            collate_fn=default_data_collator,
            num_workers=num_workers,
            pin_memory=True,
            persistent_workers=num_workers > 0,
            worker_init_fn=seed_worker,
        )

    return (
        make_loader("train", train=True),
        make_loader("validation", train=False),
        make_loader("test", train=False),
        tokenizer,
    )


if __name__ == "__main__":
    ds = load_dataset("Salesforce/wikitext", "wikitext-103-raw-v1")
    print(ds)
