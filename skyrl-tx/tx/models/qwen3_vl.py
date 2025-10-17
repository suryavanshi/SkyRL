from __future__ import annotations

from collections.abc import Sequence

from flax import nnx
import jax
from jax import numpy as jnp

from tx.layers.lora import LoRALinear
from tx.models.qwen3 import Qwen3Model


class VisionPatchEmbed(nnx.Module):
    """Lightweight patch embedding used for vision-language finetuning."""

    def __init__(self, config, *, dtype: jnp.dtype, rngs: nnx.Rngs) -> None:
        vision_config = getattr(config, "vision_config", None)
        if vision_config is None:
            raise ValueError("The provided configuration does not define a vision_config")
        patch_size = getattr(vision_config, "patch_size", 16)
        if isinstance(patch_size, Sequence):
            patch_h, patch_w = patch_size
        else:
            patch_h = patch_w = patch_size
        temporal_patch = getattr(vision_config, "temporal_patch_size", 1)
        num_channels = getattr(vision_config, "in_channels", 3)
        patch_dim = num_channels * patch_h * patch_w * temporal_patch
        hidden_size = getattr(config, "hidden_size", None) or getattr(config.text_config, "hidden_size")
        max_lora_adapters = getattr(config, "max_lora_adapters", 0)
        max_lora_rank = getattr(config, "max_lora_rank", 8)

        self.project = LoRALinear(
            patch_dim,
            hidden_size,
            max_lora_adapters=max_lora_adapters,
            max_lora_rank=max_lora_rank,
            use_bias=False,
            dtype=dtype,
            param_dtype=dtype,
            kernel_init=nnx.with_partitioning(nnx.initializers.lecun_normal(), jax.P(None, "tp")),
            rngs=rngs,
        )

    def __call__(
        self,
        pixel_values: jax.Array,
        *,
        adapter_indices: jax.Array | None = None,
    ) -> jax.Array:
        return self.project(pixel_values, adapter_indices=adapter_indices)


class Qwen3VLModel(nnx.Module):
    """Vision-language variant of the Qwen3 decoder stack."""

    def __init__(self, config, *, dtype: jnp.dtype, rngs: nnx.Rngs) -> None:
        self.config = config
        text_config = getattr(config, "text_config", config)
        self.text_model = Qwen3Model(text_config, dtype=dtype, rngs=rngs)
        self.vision_embed = VisionPatchEmbed(config, dtype=dtype, rngs=rngs)

    def _encode_images(
        self,
        pixel_values: jax.Array,
        adapter_indices: jax.Array | None,
        hidden_dtype: jnp.dtype,
    ) -> jax.Array:
        if pixel_values.shape[-1] == 0 or pixel_values.shape[1] == 0:
            hidden_size = self.text_model.config.hidden_size
            batch, tokens = pixel_values.shape[:2]
            return jnp.zeros((batch, tokens, hidden_size), dtype=hidden_dtype)
        embeddings = self.vision_embed(pixel_values, adapter_indices=adapter_indices)
        return embeddings.astype(hidden_dtype)

    @staticmethod
    def _scatter_image_tokens(
        text_embeddings: jax.Array,
        image_token_mask: jax.Array,
        image_embeddings: jax.Array,
    ) -> jax.Array:
        seq_len = text_embeddings.shape[0]
        hidden_size = text_embeddings.shape[1]

        def _body(carry, inputs):
            token_ptr, output = carry
            position, mask_value = inputs

            def _insert(carry_inner):
                ptr, out = carry_inner
                out = out.at[position].set(image_embeddings[ptr])
                return (ptr + 1, out)

            def _skip(carry_inner):
                return carry_inner

            return jax.lax.cond(mask_value, _insert, _skip, (token_ptr, output))

        init_output = jnp.zeros((seq_len, hidden_size), dtype=text_embeddings.dtype)
        (_, filled) = jax.lax.scan(
            _body,
            (0, init_output),
            (jnp.arange(seq_len, dtype=jnp.int32), image_token_mask.astype(bool)),
        )
        return jnp.where(image_token_mask[..., None], filled, text_embeddings)

    def __call__(
        self,
        input_ids: jax.Array,
        *,
        attention_mask: jax.Array | None = None,
        pixel_values: jax.Array | None = None,
        image_token_mask: jax.Array | None = None,
        adapter_indices: jax.Array | None = None,
        output_hidden_states: bool | None = None,
    ) -> dict[str, jax.Array | list[jax.Array]]:
        if (pixel_values is None) ^ (image_token_mask is None):
            raise ValueError("pixel_values and image_token_mask must both be provided for vision inputs")

        hidden_states = self.text_model.embed_tokens(input_ids)

        if pixel_values is not None and image_token_mask is not None:
            image_embeddings = self._encode_images(pixel_values, adapter_indices, hidden_states.dtype)

            def _scatter(text_embed, mask, tokens):
                return self._scatter_image_tokens(text_embed, mask, tokens)

            hidden_states = jax.vmap(_scatter)(hidden_states, image_token_mask.astype(bool), image_embeddings)

        requested_hidden_states = (
            output_hidden_states
            if output_hidden_states is not None
            else self.text_model.config.output_hidden_states
        )

        all_hidden_states: list[jax.Array] = []

        for layer in self.text_model.layers:
            if requested_hidden_states:
                all_hidden_states.append(hidden_states)

            hidden_states = layer(
                hidden_states,
                attention_mask=attention_mask,
                adapter_indices=adapter_indices,
            )

        hidden_states = self.text_model.norm(hidden_states)
        if requested_hidden_states:
            all_hidden_states.append(hidden_states)

        return {
            "last_hidden_state": hidden_states,
            "hidden_states": all_hidden_states,
        }


class Qwen3VLForConditionalGeneration(nnx.Module):
    """Causal language model with optional vision conditioning."""

    def __init__(self, config, *, dtype: jnp.dtype, rngs: nnx.Rngs) -> None:
        self.config = config
        self.model = Qwen3VLModel(config, dtype=dtype, rngs=rngs)
        text_config = self.model.text_model.config
        if not text_config.tie_word_embeddings:
            self.lm_head = nnx.Linear(
                text_config.hidden_size,
                text_config.vocab_size,
                use_bias=False,
                dtype=dtype,
                param_dtype=dtype,
                kernel_init=nnx.with_partitioning(nnx.initializers.lecun_normal(), jax.P(None, "tp")),
                rngs=rngs,
            )

    def __call__(
        self,
        input_ids: jax.Array,
        *,
        attention_mask: jax.Array | None = None,
        pixel_values: jax.Array | None = None,
        image_token_mask: jax.Array | None = None,
        adapter_indices: jax.Array | None = None,
        output_hidden_states: bool | None = None,
    ) -> dict[str, jax.Array | list[jax.Array]]:
        outputs = self.model(
            input_ids,
            attention_mask=attention_mask,
            pixel_values=pixel_values,
            image_token_mask=image_token_mask,
            adapter_indices=adapter_indices,
            output_hidden_states=output_hidden_states,
        )
        hidden_states = outputs["last_hidden_state"]
        text_model = self.model.text_model
        if text_model.config.tie_word_embeddings:
            logits = hidden_states @ text_model.embed_tokens.embedding.value.T
        else:
            logits = self.lm_head(hidden_states)

        return {"logits": logits, **outputs}

