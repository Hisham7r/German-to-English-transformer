# German-to-English Transformer

A Transformer encoder-decoder written from scratch in PyTorch and trained on Multi30k to translate German into English.

The model is written by hand in PyTorch: embeddings, positional encoding, scaled dot-product attention, multi-head attention, feed-forward blocks, the encoder and decoder stacks, the training loop, and greedy and beam search decoding. No pretrained weights are used. Outside libraries are used only for the BPE tokenizer (Hugging Face `tokenizers`), loading the dataset (`datasets`) and scoring (`sacrebleu`).

## Results

Test split, 1,000 sentences, BLEU from `sacrebleu`:

| System | BLEU |
|---|---|
| No-model baseline (copy the German unchanged) | 0.48 |
| This model, greedy decoding | **37.58** |

Greedy detail: precisions 67.7 / 44.9 / 30.6 / 21.4, brevity penalty 1.000, length ratio 1.025. The German input is wrapped in `<sos>` and `<eos>`, the same format used during training.

Best checkpoint: epoch 33, validation loss 1.7422, perplexity 5.71. 48,242,496 parameters.

**All results are on Multi30k image captions only.** These are short, clean sentences describing everyday scenes. The model has not been measured on any other kind of German text.

## How it works

```
German sentence
  -> BPE tokenizer (shared vocabulary, 8000 tokens)
  -> encode_source: [<sos>] + token ids + [<eos>]
  -> encoder (6 layers, d_model 512, 8 heads) -> encoder output, computed once
  -> decoder (6 layers), greedy: start at <sos>, take the most likely token,
     append it, repeat until <eos> or max_len
  -> output projection (weights tied to the embedding table) -> token ids
  -> clean_decode: rejoin subword pieces, fix spacing
  -> English sentence
```

The vocabulary is shared between both languages, and one weight matrix is used for the encoder embedding, the decoder embedding and the output projection.

## Quick start

### 1. Install

```bash
python -m venv .venv
.venv\Scripts\activate          # Windows; use source .venv/bin/activate on Linux or macOS
pip install -r requirements.txt
```

### 2. Add the model weights

**The trained weights are not stored in this repository** (the file is 184.5 MiB, and `experiments/` is gitignored). They are attached to the [GitHub release v1.0](https://github.com/Hisham7r/German-to-English-transformer/releases/tag/v1.0) and can be downloaded here:

https://github.com/Hisham7r/German-to-English-transformer/releases/download/v1.0/best_model_weights.pt

Save the file as `experiments/best_model_weights.pt`, creating the `experiments/` folder if it does not exist. That is all the API needs.

To check the download, its SHA-256 is `0d3ac6fd514c0c730584e132984e90276ea41d9cf462ed1a2ff00ef0f9eb6d55`:

```powershell
Get-FileHash experiments\best_model_weights.pt -Algorithm SHA256
```

```bash
sha256sum experiments/best_model_weights.pt
```

`src/evaluate.py` is the exception: it needs the full checkpoint at `experiments/best_model.pt`. That file (552.8 MiB, it also holds the optimizer state) is not published, so evaluating means training your own checkpoint first.

### 3. Start the API

```bash
python -m uvicorn src.app:app --host 127.0.0.1 --port 8000
```

Startup takes a while. The model loads, and the subword-boundary table is built from the training split, which needs the dataset to be available.

Once the server runs, the translation page opens at http://127.0.0.1:8000/ in a browser.

Then translate a sentence:

```bash
curl -X POST http://127.0.0.1:8000/translate \
  -H "Content-Type: application/json" \
  -d '{"text": "Ein Mann geht durch die Stadt."}'
```

Response:

```json
{"translation": "A man is walking through the city.", "time_taken": 0.667}
```

`time_taken` is seconds. `GET /` serves the translation page; the other endpoints are `GET /health` and the generated API docs at `/docs`. The input limit is 250 characters: empty text, text of only spaces and longer text return status 422.

### 4. Train

```bash
python -m src.train              # full run; needs a GPU in practice
python -m src.train --smoke      # tiny CPU check of the pipeline, not a real run
```

Hyperparameters live in `configs/config.yaml`, not in the code.

### 5. Evaluate

```bash
python -m src.evaluate --beam-size 1 --split test
```

Flags: `--beam-size`, `--alpha`, `--split test|validation`, `--start`, `--limit`.

## What I learned

**An input-format bug was costing a large amount of BLEU.** Training wrapped the German source in `<sos>` and `<eos>`, but the decoding scripts did not. The model was being fed a format it had never seen. On the first 200 validation sentences, greedy decoding scored 26.01 without the markers and 40.39 with them. The fix was one shared `encode_source` function used by both training and decoding.

Two earlier test-set numbers, 24.34 for greedy and 30.17 for beam 4, were measured with that wrong input format. **They are not quality numbers for this model** and are kept only as a record of the bug.

Most of what looked like a decoding problem was this bug. Repeated words in the output had been blamed on greedy decoding and on the model itself.

**Beam search did not clearly help.** On the first 200 validation sentences, beam 4 scored 41.08 against greedy's 40.39. A paired bootstrap of 1,000 resamples gave a mean difference of 0.86 BLEU with a 95% range of -0.29 to 2.41. The range includes zero, so **the gain is not proven**. Beam 4 also ran about 19 times slower, 9.63 seconds per sentence against 0.52 for greedy. Greedy is what the API uses.

**Measure instead of assuming.** A shorter learning-rate warmup seemed reasonable for a small dataset, but 1,000 warmup steps made training diverge. The paper's 4,000 worked.

## Project structure

```
configs/config.yaml     all hyperparameters
data/                   trained BPE tokenizer
src/data/               tokenizer, dataset, collate_fn, encode_source, detokenizer
src/models/             embeddings, attention, feed-forward, encoder, decoder, transformer
src/training/           learning-rate schedule, label smoothing
src/train.py            training loop
src/decode.py           greedy and beam search decoding
src/evaluate.py         BLEU scoring on a split
src/serve.py            load_model and translate
src/app.py              FastAPI app
src/static/index.html   web page served at /
src/test_parity.py      serving parity test
src/check_*.py          analysis scripts for individual experiments
docs/experiment_log.yaml  the training run, every result, and the limitations
experiments/            checkpoints and result files (gitignored)
```

## Testing

Each model file has its own test block that checks output shapes and masking:

```bash
python -m src.models.attention
python -m src.models.multi_head_attention
python -m src.models.encoder
python -m src.models.decoder
python -m src.models.transformer
```

The serving parity test checks that the API path agrees with the saved evaluation output. For the first 200 validation sentences it compares the token ids the service builds against `encode_source`, and its translations against the saved greedy results:

```bash
python -m src.test_parity
```

It needs `experiments/best_model_weights.pt` and the saved results file. It reported 200 of 200 matching.

There is no automated test suite yet.

## Limitations

- Trained and evaluated on Multi30k image captions only.
- The vocabulary carries no word-boundary marker, so rejoining subword pieces into words is a heuristic and sometimes produces a malformed word.
- Beam size and length alpha are not tuned.
- The Docker build has not been completed.

## Roadmap

- **Docker:** a Dockerfile is written on an unmerged branch. The build has not been completed, so the container is untested.
- **Frontend:** a simple web page for the API. Not started.

## Reference

Vaswani et al., 2017. "Attention Is All You Need." NeurIPS.
