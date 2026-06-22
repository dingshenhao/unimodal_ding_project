# Linux 24GB GPU Run Notes

## Before running

Run commands from the project root:

```bash
cd /path/to/recognition
```

If some model folders were copied earlier, merge them back into the same relative
paths used by `configs/model_paths.json`, for example:

```text
models/text_semantic/kalm-embedding-v2_5
models/text_semantic/multilingual-e5-large-instruct
models/text_semantic/ritrieve-zh-v1
models/text_semantic/qwen3-embedding-8b
```

The benchmark script uses relative paths. `dataset/output_data.json` stores
audio paths like `dataset/merged_audio/example.wav`, and the code still resolves
older absolute audio paths by filename if an old JSON is passed in manually.

## Environment

Install a CUDA build of PyTorch first, then install the remaining packages:

```bash
pip install sentence-transformers transformers librosa soundfile safetensors scikit-learn pandas numpy
```

Check CUDA:

```bash
python - <<'PY'
import torch
print(torch.__version__)
print(torch.cuda.is_available())
print(torch.cuda.get_device_name(0) if torch.cuda.is_available() else "no cuda")
PY
```

## Quick smoke tests

```bash
python benchmarks/benchmark_semantic_models.py --device cuda --dtype float16 --sample-size 12 --max-audio-seconds 5 --text-batch-size 1 --models qwen3_embedding_0_6b qwen3_embedding_4b baseline_wav2vec2_base_960h wavlm_large
```

## Full candidate tests

Run text and audio separately:

```bash
python benchmarks/benchmark_semantic_models.py --device cuda --dtype float16 --groups text_semantic --sample-size 80 --text-batch-size 1
python benchmarks/benchmark_semantic_models.py --device cuda --dtype float16 --groups audio_semantic --sample-size 80 --max-audio-seconds 20
```

Recommended first-pass selection order:

1. Text: `qwen3_embedding_0_6b`, `qwen3_embedding_4b`, then any restored light models such as `kalm_embedding_v2_5`, `multilingual_e5_large_instruct`, `ritrieve_zh_v1`.
2. Audio: `wavlm_large` first, then `baseline_wav2vec2_base_960h`.
3. Skip `baseline_sentence_bert`; it produces non-finite embeddings in the current smoke test.
4. `lco_embedding_omni_*` and `qwen2_audio_7b` are present as files, but the current lightweight benchmark does not implement a fair embedding extractor for them.

Results are written to:

```text
benchmarks/results/semantic_model_benchmark_latest.md
benchmarks/results/semantic_model_benchmark_latest.csv
```
