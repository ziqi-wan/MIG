# MIG: Preserving Multimodal Capabilities via Importance-Guided Sparse Adaptation

**AAAI 2027**

MIG estimates how much each output row of a decoder FFN down-projection contributes to answers on text-only and image–text calibration examples. It refines the row rankings using attention-guided context scores, then fine-tunes a layer-balanced subset of low-importance rows.

![MIG architecture showing attribution of FFN rows, context-guided row selection, and sparse fine-tuning of selected rows.](assets/architecture.png)

## Code structure

| File | Role |
| --- | --- |
| `mig_core/attribution.py` | Computes row importance from activations and gradients, with attention-derived weights for context refinement. |
| `mig_core/selection.py` | Combines text and image–text scores, reranks candidates using context, and selects rows under a layer-balanced budget. |
| `mig_core/linear.py` | Splits a linear layer into trainable and frozen rows and merges them back into a dense layer. |
| `example.py` | Runs a small CPU example of row selection, a sparse update, and dense merging. |

## Connect a decoder

1. **Prepare calibration inputs.** Assemble the embeddings as your decoder expects and align the labels and masks with the full sequence, including any visual tokens. Collect the FFN down-projections in decoder order.
2. **Compute row scores.** Run `IntegratedGradientAttributor.attribute_inputs` with the model in evaluation mode and gradients enabled. For context refinement, pass `context_weights` the post-softmax attention tensors from the same forward pass that produced the answer score.
3. **Select rows.** Aggregate the base and context scores and their valid-step counts for each modality. Combine the modalities with `fuse_modal_scores` and `fuse_valid_step_counts`, then pass the four resulting maps to `select_rows`.
4. **Fine-tune and merge.** Freeze the backbone and replace each down-projection that has selected rows with `MIGLinear(original_layer, layer_rows)`. Create the optimizer over the trainable parameters, fine-tune on your task, and use `merge_linear` to export each updated layer as a dense linear layer.

## License

See [LICENSE](LICENSE) for the MIT terms and upstream notice.
