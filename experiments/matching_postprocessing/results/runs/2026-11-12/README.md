# November 12 fine-tuning runs

**[Current comparison tables](../../README.md)** · [Training commands](../../../README.md)

| File per backbone | Contents |
| --- | --- |
| `baseline.json` | C5 methods before fine-tuning, with embedding and crop-index hashes. |
| `fine_tuned.json` | The same evaluation after S02 checkpoint selection. |
| `training.json` | Training recipe, checkpoint-selection history and W&B reference. |
| [s05-comparison.json](s05-comparison.json) | Original combined training comparison. |

Training used 7,665 crops from 184 identities in S01/S03/S04. S02 selects checkpoints and post-processing settings; S05 reports results. DINOv3-B uses the timm adapter's average pooling and 256-pixel input with BF16 evaluation; the other runs use FP16. These are preserved historical records, with raw metrics expressed as fractions.
