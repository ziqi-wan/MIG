# MIG: Preserving Multimodal Capabilities via Importance-Guided Sparse Adaptation

**AAAI 2027** · Ziqi Wan, Haiyang Wen, Lingling Song, Chao Yang  
School of Computer Science, Hubei University, Wuhan 430062, China  
Corresponding authors: Lingling Song (linglingsong@hubu.edu.cn) and Chao Yang (stevenyc@hubu.edu.cn).

MIG estimates how strongly each output row of a decoder FFN down-projection contributes to answers on text and image–text calibration examples. It uses attention-guided context scores to refine the ranking, then trains a layer-balanced subset of low-importance rows. The paper studies LLaVA and InstructBLIP. This repository provides a model-independent PyTorch reference. To use it with your decoder, supply the calibration forward pass, data and downstream training loop.

## Try the code

From the repository root, install the dependencies in your Python environment and run the example on CPU.

```bash
python -m pip install -r requirements.txt
python example.py
```

The CPU example creates synthetic score matrices in memory, selects four of forty output rows, performs one optimizer update and checks the dense merge. It illustrates the interface. Compute scores on your own calibration samples for a real model.

| File | Role |
| --- | --- |
| `mig_core/attribution.py` | Midpoint activation–gradient attribution, teacher-forced answer scoring and attention-derived token weights |
| `mig_core/selection.py` | Per-layer normalization, text/image–text fusion and layer-balanced selection with context reranking |
| `mig_core/linear.py` | Trainable/frozen row split and merge back into a dense PyTorch linear layer |
| `example.py` | Small runnable example of selection and a sparse update |

## Connect a decoder

1. **Prepare a calibration example.** Assemble the text or image–text embeddings exactly as your decoder expects. Align labels, the answer mask and the valid-token mask to this sequence, including any visual prefix. Use an evaluation-mode model with gradients enabled and collect the FFN down-projection modules in decoder order.
2. **Compute row scores.** Pass the assembled embeddings, a scalar answer-scoring callback and the named target modules to `IntegratedGradientAttributor.attribute_inputs`. The default uses eight midpoint steps. For each midpoint the context callback runs a gradient-enabled forward that exposes the actual post-softmax attention tensors used to compute the answer score. Pass these tensors in the same layer order to `context_weights`. The callback template below assumes one calibration example. Supply your decoder forward function and the aligned tensors.
3. **Aggregate and select.** Aggregate positive and negative contributions and valid-step counts across your calibration examples for each modality. Add the positive and negative magnitudes to obtain base and context maps of shape `[layers, output_rows]`. Use `fuse_modal_scores` separately for base and context (text and image–text weights 0.5 each), and `fuse_valid_step_counts` for their respective count maps. Pass the four fused maps to `select_rows`. The reference uses a 3× candidate pool and combines the base and context ranks with weights 0.7 and 0.3. Quotas 10, 20 and 30 denote percentages of target output rows. The selector expects equal output width across target layers.
4. **Patch and train.** Freeze the backbone, replace each selected down-projection with `MIGLinear(original_layer, layer_rows)`, and leave layers with an empty selection frozen. Create the optimizer after patching and pass only trainable parameters. Apply your downstream training objective as usual. To export dense weights, replace each patched layer with `merge_linear(layer)`.

### Calibration callback template

```python
from mig_core.attribution import IntegratedGradientAttributor, context_weights, mean_answer_log_prob

# Implement decoder_forward for your model. Return logits aligned with labels,
# and the differentiable attention maps when requested.
def score_fn(embeds):
    logits, _ = decoder_forward(embeds, return_attention=False)
    return mean_answer_log_prob(logits, labels, answer_mask)

def context_fn(embeds):
    x = embeds.detach().requires_grad_(True)
    logits, attentions = decoder_forward(x, return_attention=True)
    score = mean_answer_log_prob(logits, labels, answer_mask)
    return context_weights(score, attentions, answer_mask, attention_mask)

result = IntegratedGradientAttributor(model, steps=8).attribute_inputs(
    inputs_embeds.detach(), score_fn, named_down_projections,
    context_token_weight_fn=context_fn,
)
```

Each layer result contains positive/negative attribution vectors, context-weighted counterparts and valid-step counts. Row indices are generated from these scores when you run selection. The shared selector supports both original tie conventions. The selection CLI chooses average ranks for LLaVA and stable ranks for InstructBLIP.

## Generate row indices from your scores

Save the aggregated attribution statistics in an HDF5 file. Each dataset has shape `[layers, output_rows]`. Use each of the four prefixes below with each of the three suffixes, giving 12 datasets in total.

| Statistic | HDF5 names |
| --- | --- |
| Prefixes | `text_`, `mm_`, `text_ctx_`, `mm_ctx_` |
| Suffixes | `pos_scores`, `neg_scores`, `valid_step_counts` |
| File attributes | `score_variant` = `mig_signed_context_midpoint`; `ig_steps` = the number of midpoint steps used |

For example, `mm_ctx_pos_scores` contains the positive, context-weighted scores for image–text examples. Run the matching command on your own score file.

```bash
python scripts/select_rows.py --backbone llava --scores outputs/llava/scores.h5 --output-dir outputs/llava/rows --quota q10
python scripts/select_rows.py --backbone instructblip --scores outputs/instructblip/scores.h5 --output-dir outputs/instructblip/rows --quota q10
```

The LLaVA command writes `shared_mig_q10_seed42.json` as a list of row lists in decoder order. The InstructBLIP command writes `mig_q10.json` with layer lists under `rows_by_layer`, keyed by the layer number as a string. Use the corresponding list for each target layer. The selection CLI resolves relative paths from the repository root and accepts absolute paths. Append `--dry-run` to preview the paths or use `--help` to see all options.

For either model, locate the decoder's FFN down-projections and freeze the backbone. For example, once your training code has a decoder layer and its nonempty list of row indices, attach the sparse layer as follows. Create your optimizer after replacing the layers.

```python
from mig_core.linear import MIGLinear, merge_linear

layer.mlp.down_proj = MIGLinear(layer.mlp.down_proj, layer_rows)
# Run your downstream training loop, then export the updated dense layer.
layer.mlp.down_proj = merge_linear(layer.mlp.down_proj)
```

## Compare scores and run checks

The forgetting utility accepts JSON objects mapping dataset names to scores, or CSV files with `dataset` and `score` columns. For each dataset present in both inputs, it computes `max(0, base_score - adapted_score)` in the original score units. It reports the mean, the maximum, and the number of drops greater than one.

```bash
python scripts/compute_forgetting.py --base outputs/base.json --scores outputs/adapted.json
python -m unittest discover -s tests -v
```

The CPU tests check row budgets on synthetic scores and verify the sparse layer's forward pass, gradients, state reload and dense merge.

## License

See [LICENSE](LICENSE) for the MIT terms and the original upstream notice.
