# Reference: MiewID `transformers` Compatibility Notes

**Source**: `conservationxlabs/miewid-msv3` model config and model code on Hugging Face, Hugging Face `PreTrainedModel.post_init` documentation, and Hugging Face community discussion `DeBERTa model has no attribute all_tied_weights_keys`.
**Date Captured**: 2026-03-16
**Type**: documentation
**Why It Matters Here**: The current Lynx pipeline depends on `conservationxlabs/miewid-msv3`, and the active workspace `transformers` build is newer than the model's declared compatibility version.

## Summary

The `conservationxlabs/miewid-msv3` model config declares `transformers_version: 4.45.0.dev0`, while this workspace currently resolves `transformers` from the latest upstream git. The remote model code does not define `all_tied_weights_keys`, and Hugging Face's current loading path now expects that mapping during `mark_tied_weights_as_initialized`. Hugging Face docs and community guidance indicate this class of failure is usually caused by older remote model code missing the newer `post_init`/tied-weight initialization expectations.

## Key Takeaways

- `miewid-msv3` was authored against a 4.45-era `transformers` API, not the current 4.57+/git API surface.
- The failure is a compatibility mismatch at model bootstrap, not a Lynx dataset or clustering bug.
- A repo-local loader shim is safer here than downgrading the whole workspace `transformers` dependency, because Salamander segmentation and other pipelines also rely on the current stack.

## Evidence Or Claims Worth Testing

- A temporary patch around `mark_tied_weights_as_initialized` should let `AutoModel.from_pretrained(..., trust_remote_code=True)` load MiewID under the current workspace environment.
- If a rerun still fails after the loader shim, the fallback option is a species-specific env pin closer to `transformers==4.45.x`.

## Connections

- Related experiments: `experiments/05-local-matching/002-lynx-miew-cropblack-local-bakeoff`
- Related working-knowledge entries: `docs/concepts/working-knowledge.md`

## Action For This Workspace

- Default to adopt / test / ignore: adopt the loader shim first, because it is narrower than a global dependency downgrade.
- Concrete follow-up: rerun one blocked Lynx control variant after the shim lands, then relaunch the full `LYNX-01` sweep only if the control bootstraps cleanly.

## Confidence And Limits

- Confidence: medium
- Main limitation: the Hugging Face discussion describes the same symptom pattern but is not specific to MiewID; the exact local fix still needs rerun validation.

## Raw Notes

- Model config: `https://huggingface.co/conservationxlabs/miewid-msv3/blob/main/config.json`
- Model code: `https://huggingface.co/conservationxlabs/miewid-msv3/blob/main/modeling_miewid.py`
- HF docs: `https://huggingface.co/docs/transformers/main/en/main_classes/model#transformers.PreTrainedModel.post_init`
- HF discussion: `https://huggingface.co/microsoft/Florence-2-base-ft/discussions/16`
