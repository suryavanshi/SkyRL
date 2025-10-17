from __future__ import annotations

import base64
from io import BytesIO
from typing import Any

import jax.numpy as jnp
import numpy as np
from datasets import Dataset
from PIL import Image
from transformers import AutoProcessor, PreTrainedTokenizer

from tx.loaders.common import LoaderIterator


def _load_image(source: Any) -> Image.Image:
    if isinstance(source, Image.Image):
        return source.convert("RGB")
    if isinstance(source, bytes):
        return Image.open(BytesIO(source)).convert("RGB")
    if isinstance(source, str):
        if source.startswith("data:image"):
            payload = source.split(",", 1)[1]
            return Image.open(BytesIO(base64.b64decode(payload))).convert("RGB")
        try:
            with open(source, "rb") as handle:
                return Image.open(handle).convert("RGB")
        except FileNotFoundError as exc:
            raise ValueError(f"Unable to resolve image reference: {source}") from exc
    raise TypeError(f"Unsupported image payload type: {type(source)}")


def _extract_images(messages: list[dict[str, Any]]) -> list[Image.Image]:
    images: list[Image.Image] = []
    for message in messages:
        content = message.get("content")
        if isinstance(content, list):
            for chunk in content:
                if isinstance(chunk, dict) and chunk.get("type") == "image":
                    image_ref = chunk.get("image") or chunk.get("image_url") or chunk.get("path")
                    if image_ref is None:
                        continue
                    images.append(_load_image(image_ref))
    return images


def vision_chat(
    tokenizer: PreTrainedTokenizer,
    dataset: Dataset,
    batch_size: int,
    *,
    processor=None,
) -> LoaderIterator:
    if processor is None:
        processor = AutoProcessor.from_pretrained(tokenizer.name_or_path)

    def _token_id(token: str) -> int | None:
        token_id = tokenizer.convert_tokens_to_ids(token)
        if token_id is None:
            return None
        if tokenizer.unk_token_id is not None and token_id == tokenizer.unk_token_id:
            return None
        return token_id

    image_pad_id = _token_id("<|image_pad|>")
    if image_pad_id is None:
        raise ValueError("The tokenizer does not define the <|image_pad|> token required for vision inputs")
    vision_start_id = _token_id("<|vision_start|>")
    vision_end_id = _token_id("<|vision_end|>")

    for batch_data in dataset.shuffle().iter(batch_size=batch_size):
        prompts: list[str] = []
        images_per_sample: list[list[Image.Image]] = []

        for messages in batch_data["messages"]:
            prompts.append(
                processor.apply_chat_template(messages, add_generation_prompt=False, tokenize=False)
            )
            images_per_sample.append(_extract_images(messages))

        processed = processor(
            text=prompts,
            images=[imgs or [] for imgs in images_per_sample],
            return_tensors="pt",
            padding=True,
        )

        input_ids = processed["input_ids"].numpy()
        attention_mask = processed["attention_mask"].numpy()
        pixel_values = processed["pixel_values"].numpy()  # [total_image_tokens, patch_dim]

        image_token_mask = input_ids == image_pad_id

        token_counts = np.asarray(image_token_mask.sum(axis=1), dtype=np.int32)
        patch_dim = pixel_values.shape[-1] if pixel_values.ndim == 2 else 0
        max_tokens = int(token_counts.max()) if token_counts.size else 0

        pixel_batches: list[np.ndarray] = []
        offset = 0
        for count in token_counts:
            count_int = int(count)
            if count_int == 0:
                pixel_batches.append(np.zeros((max_tokens, patch_dim), dtype=pixel_values.dtype))
                continue
            chunk = pixel_values[offset : offset + count_int]
            offset += count_int
            padded = np.zeros((max_tokens, patch_dim), dtype=pixel_values.dtype)
            padded[:count_int] = chunk
            pixel_batches.append(padded)

        if pixel_batches:
            stacked_pixels = np.stack(pixel_batches, axis=0)
        else:
            stacked_pixels = np.zeros((len(prompts), max_tokens, patch_dim), dtype=np.float32)

        text = input_ids[:, :-1]
        attention = attention_mask[:, :-1]
        targets = input_ids[:, 1:].copy()
        loss_mask = attention_mask[:, 1:].copy()

        image_mask_shifted = image_token_mask[:, 1:]
        ignore_mask = image_mask_shifted
        if vision_start_id is not None:
            ignore_mask = ignore_mask | (input_ids[:, 1:] == vision_start_id)
        if vision_end_id is not None:
            ignore_mask = ignore_mask | (input_ids[:, 1:] == vision_end_id)

        loss_mask[ignore_mask] = 0
        targets[loss_mask == 0] = -100

        yield {
            "text": jnp.asarray(text, dtype=jnp.int32),
            "attention_mask": jnp.asarray(attention, dtype=jnp.int32),
            "target": jnp.asarray(targets, dtype=jnp.int32),
            "loss_mask": jnp.asarray(loss_mask, dtype=jnp.int32),
            "pixel_values": jnp.asarray(stacked_pixels, dtype=jnp.float32),
            "image_token_mask": jnp.asarray(image_token_mask[:, :-1], dtype=jnp.int32),
        }, {
            "shape": tuple(text.shape),
            "tokens": int(attention.sum()),
        }

