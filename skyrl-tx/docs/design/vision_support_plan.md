# Vision Model Support Plan

## Current Architecture Snapshot
- **Model stack** – `tx.models.qwen3.Qwen3ForCausalLM` implements a text-only transformer with LoRA-ready attention/MLP blocks driven by `Qwen3Config`, and assumes inputs are token IDs plus attention masks.【F:tx/models/qwen3.py†L1-L405】
- **Training CLI** – `tx.run.train` loads a Hugging Face config/tokenizer, selects a loader, and trains via text batches containing `input_ids`, `attention_mask`, and next-token targets; it has no concept of vision features.【F:tx/run/train.py†L34-L107】
- **Dataset loaders** – The default loader tokenizes raw text batches, pads to a fixed multiple, and returns language-model tensors; image modalities are unsupported.【F:tx/loaders/text.py†L8-L19】
- **Tinker service** – REST schemas and the background engine operate on language-model tensors and LoRA adapters; payloads carry only token data and scalar optimizer settings.【F:tx/tinker/api.py†L56-L199】【F:tx/tinker/engine.py†L1-L191】

## Target Vision Capability
Add first-class multimodal support so SkyRL tx can serve and finetune vision-language models such as `Qwen/Qwen3-VL-8B-Instruct`. The implementation ships:
1. A multimodal model runtime that projects Qwen3 patch embeddings into the existing decoder stack.
2. Training/finetuning loops that accept mixed image-text batches and mask image placeholders from the loss.
3. Dataset tooling that ingests chat-style prompts with inline images (e.g., ShareGPT4V, LLaVA-Instruct).

## Design Pillars & Decisions
1. **Model Abstraction**
   - Implement `tx.models.qwen3_vl.Qwen3VLForConditionalGeneration`, which composes the text decoder with a LoRA-enabled `VisionPatchEmbed` mapping flattened patch features to the text hidden size.【F:tx/models/qwen3_vl.py†L1-L170】
   - Extend `tx.models.qwen3.Qwen3Model` to accept optional `inputs_embeds` so multimodal callers can splice projector outputs into the transformer. Register the new architecture under `tx.models.__all__` so `AutoConfig.architectures=['Qwen3VLForConditionalGeneration']` resolves automatically.【F:tx/models/qwen3.py†L316-L405】【F:tx/models/__init__.py†L1-L11】

2. **Multimodal Inputs**
   - Batch dictionaries now include `pixel_values` (padded `[B, N_patch, patch_dim]` arrays), `image_token_mask` (aligned with `<|image_pad|>` spans), and `loss_mask` so the training loss ignores image placeholders.【F:tx/loaders/vision_chat.py†L1-L142】【F:tx/run/train.py†L18-L124】
   - `tx.run.train` auto-instantiates a `transformers.AutoProcessor` when a `vision_config` is present (or when `--processor` is supplied), wiring it through to loaders while persisting processor artefacts alongside the tokenizer.

3. **Dataset & Loader Extensions**
   - `tx.loaders.vision_chat` resolves image payloads embedded in chat messages (file paths, bytes, or base64), applies the Qwen3 processor, pads patch embeddings per batch, and constructs shifted labels with image tokens masked from loss.【F:tx/loaders/vision_chat.py†L1-L142】
   - Loader plumbing accepts an optional processor handle, enabling `--loader tx.loaders.vision_chat` without affecting existing text loaders.【F:tx/loaders/__init__.py†L1-L11】

4. **Tinker Engine Enhancements**
   - Pending follow-up. The mock engine still serves text-only payloads; extending the request schema and batching logic for image tokens is slated for a later milestone once the standalone training path is hardened.

5. **Configuration & CLI**
   - `tx.run.train` exposes `--processor` to override the processor source when needed and continues to surface optimizer/tensor-parallel controls for both text-only and multimodal runs.【F:tx/run/train.py†L18-L124】

6. **Testing Strategy**
   - Short-term validation relies on smoke tests that instantiate processors, loaders, and multimodal forwards locally. Automated coverage will expand with synthetic projector tests and API exercises once the image pipeline stabilises.

7. **Documentation & Examples**
   - Extend usage docs with a multimodal walkthrough once the API stabilises; include GPU memory tuning tips and dataset preparation guidance.

## Incremental Delivery Plan
1. **Scaffolding (PR1)** – Introduce the `qwen3_vl` module, model-class registration, and golden-path unit tests using dummy data.
2. **Data Pipeline (PR2)** – Ship the multimodal loader, processor integration, and CLI switches. Include docs for dataset expectations and ensure pure text use still works.
3. **Engine & API (PR3)** – Extend REST schemas and engine loops for multimodal batches, plus weight-save/restore tweaks.
4. **Finishing (PR4)** – Add documentation, examples, and regression tests. Iterate on performance knobs (micro-batching, padding strategies) based on profiling.

Each milestone should keep the system runnable for text-only users; feature flags and config defaults must avoid breaking existing deployments.
