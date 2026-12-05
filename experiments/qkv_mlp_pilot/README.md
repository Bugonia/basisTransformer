# QKV projection experiments

We trained byte-level decoder Transformers with standard linear Q/K/V projections and with independent GELU MLPs for Q, K, and V. Within each primary comparison, the decoder configuration, initialization outside QKV, training batches, and optimizer schedule were paired by seed. The direct-MLP comparisons hold training steps fixed and allow parameter counts and training time to differ.

In the largest comparison, the three-layer MLP improved the enwik9 holdout loss by **0.0134 bits/byte (0.93%)** across two seeds. Parameters rose from **25.37M to 37.95M**, and mean observed single-GPU time rose from **267 s to 547 s**, including evaluation and checkpoint writes. This is a modest loss improvement for the added cost in the measured setup. At 6 layers and width 192, enlarging the training corpus from 90M to 270M bytes improved both architectures on the common enwik9 holdout, with a similar MLP advantage at both corpus sizes.

## Final test results

Losses are in bits per byte. Each row averages paired runs on the same held-out evaluation samples. Parameter counts cover the full decoder, including its QKV projections. The largest model uses three linear layers with two GELU activations in each projection. The other rows use two linear layers with one GELU.

| Decoder | Training bytes available | Steps | Test split | Linear params | MLP params | Linear loss | MLP loss | Absolute gain | Seeds |
| --- | ---: | ---: | --- | ---: | ---: | ---: | ---: | ---: | ---: |
| 4 layers, width 128 | 90M | 2,400 | enwik8 | 836,736 | 1,033,344 | 2.5414 | 2.4929 | 0.0485 | 3 |
| 4 layers, width 128 | 90M | 10,000 | enwik8 | 836,736 | 1,033,344 | 2.0198 | 2.0035 | 0.0163 | 3 |
| 4 layers, width 128 | 90M | 30,000 | enwik8 | 836,736 | 1,033,344 | 1.8648 | 1.8443 | 0.0205 | 3 |
| 6 layers, width 192 | 90M | 30,000 | enwik8 | 2,730,432 | 3,393,984 | 1.6864 | 1.6653 | 0.0211 | 3 |
| 6 layers, width 192 | 270M | 30,000 | enwik8 | 2,730,432 | 3,393,984 | 1.6779 | 1.6586 | 0.0193 | 3 |
| 6 layers, width 192 | 90M | 30,000 | enwik9 shared holdout | 2,730,432 | 3,393,984 | 1.6980 | 1.6801 | 0.0179 | 3 |
| 6 layers, width 192 | 270M | 30,000 | enwik9 shared holdout | 2,730,432 | 3,393,984 | 1.6787 | 1.6612 | 0.0175 | 3 |
| 8 layers, width 512 | 984.9M | 30,000 | enwik8 | 25,371,136 | 37,954,048 | 1.5251 | 1.5077 | 0.0173 | 2 |
| 8 layers, width 512 | 984.9M | 30,000 | enwik9 shared holdout | 25,371,136 | 37,954,048 | 1.4496 | 1.4362 | 0.0134 | 2 |

In the 4-layer, 30,000-step run, the mean validation gap was 0.0208, 0.0199, and 0.0222 bits/byte in favor of the MLP at steps 10,000, 20,000, and 30,000. In the 8-layer run, the MLP started behind and ended with a 0.0101 bits/byte validation advantage. Comparisons between the 6-layer and 8-layer runs combine changes in decoder size, training corpus, and projection depth.

## Residual MLP pilots

The initial pilots used residual bottlenecks with input RMS normalization and output layer normalization. At model width 128, the linear baseline and the residual bottleneck variants with hidden width 64 each used **836,736 parameters**. At 800 steps, applying the residual MLP to Q and K yielded 3.3369 bits/byte on the enwik8 test set compared with 3.3605 for the linear baseline. At 2,400 steps the linear baseline reached 2.5414, followed by Q only at 2.5661, Q and K at 2.5974, and QKV at 2.5986. Expanding the residual QKV bottleneck to 256 reached 2.5114 at 2,400 steps with **1,426,560 parameters**, 70.5% above the linear baseline. [Matched-parameter pilot](summary.json) · [Wider residual pilot](wide_summary.json)

## Data and metric files

The corpus uses raw bytes from the same English Wikipedia dump. The original enwik8 split uses bytes 0–90M for training, 90M–95M for validation, and 95M–100M for testing. The 270M training pool adds 180M bytes from enwik9 beyond the original enwik8 prefix. The 984,931,822-byte pool excludes the original enwik8 holdouts and the pages containing the five disjoint enwik9 holdout segments. Training windows stay inside their source intervals. The enwik9 metric averages equally across the five segments, with identical sampled windows for all models. The 30,000-step runs draw 122,880,000 target bytes per seed from their respective training pools. [enwik8 and enwik9 provenance](https://mattmahoney.net/dc/textdata.html)

- [4-layer direct MLP, 2,400 steps](direct_summary.json), [10,000 steps](direct_10k_summary.json), and [30,000 steps](direct_30k_summary.json).
- [6-layer scale comparison](direct_30k_scale_summary.json) and [270M corpus expansion](direct_30k_corpus_summary.json).
- [Common-holdout rerun, with both corpora and both test splits](direct_30k_shared_holdout_summary.json).
- [8-layer three-layer MLP comparison](direct_8l512_3layer_enwik9_summary.json).

The supplementary JSON records preserve per-seed validation curves, final test losses, training settings, and dataset hashes. Absolute file paths have been reduced to file names. Input archives come from the corpus provider.

## Reproduce the 8-layer runs

Run from the repository root with NumPy and CUDA-enabled PyTorch. The original runs used PyTorch 2.11 with CUDA 12.8 on NVIDIA L40S GPUs. Both variants use 16 attention heads, context 128, batch 32, bfloat16 autocast, and AdamW with a peak learning rate of `6e-4`, 120 warmup steps, cosine decay to `6e-5`, and gradient clipping at 1.0.

```bash
pilot=experiments/qkv_mlp_pilot
python3 prepare_enwik8.py --data-dir data --url https://mattmahoney.net/dc/enwik8.zip
curl --fail --location https://mattmahoney.net/dc/enwik9.zip -o data/enwik9.zip
python3 "$pilot/prepare_enwik_extension.py" --archive data/enwik9.zip \
  --enwik8 data/enwik8.txt --output data/enwik_extra180m.bin
python3 "$pilot/prepare_wiki_holdout.py" --archive data/enwik9.zip \
  --train-metadata data/enwik_extra180m.json --output data/qkv_holdout
python3 "$pilot/prepare_wiki_training_pool.py" --archive data/enwik9.zip \
  --enwik8 data/enwik8.txt --holdout-metadata data/qkv_holdout/metadata.json \
  --output data/enwik9_train_extra.bin

# Run each (variant, seed) pair on its own GPU.
run_qkv() {
  CUDA_VISIBLE_DEVICES="$1" python3 "$pilot/train.py" \
    --data data/enwik8.txt --output runs/qkv-8l512 \
    --train-extra-data data/enwik9_train_extra.bin \
    --train-extra-metadata data/enwik9_train_extra.json \
    --width 512 --layers 8 --heads 16 --projection-hidden 512 --projection-layers 3 \
    --steps 30000 --warmup-iters 120 --eval-every 400 \
    --variants "$2" --seeds "$3" --extra-test-data data/qkv_holdout/*.bin \
    --save-final-model
}
run_qkv 0 linear 42 &
run_qkv 1 linear 43 &
run_qkv 2 plain_qkv 42 &
run_qkv 3 plain_qkv 43 &
wait
```
