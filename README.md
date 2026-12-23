# Small Model Intents

Fine-tune a 135 million parameter model on a laptop to recognize what a bank customer wants,
then check whether that was worth it against a much simpler method.

Training works: accuracy goes from 19% to 85% in about 90 seconds. It was not worth it here.
Embeddings with logistic regression reach 90% and answer about 20 times faster.

<!-- benchmark:start -->
| Model | Accuracy | 95% interval | Time per question |
|---|---|---|---|
| Base model, 135M | 19.3% | 16% to 23% | 61 ms |
| Fine-tuned with LoRA | 85.1% | 82% to 88% | 62 ms |
| Embeddings + logistic regression | 90.1% | 88% to 92% | 3 ms |
<!-- benchmark:end -->

## How it works

1. **Data:** 30 questions for each of the 77 intents in
   [Banking77](https://arxiv.org/abs/2003.04807), written as a question and its topic.
2. **Train:** LoRA freezes [SmolLM2-135M](https://huggingface.co/HuggingFaceTB/SmolLM2-135M-Instruct)
   and trains two thin matrices next to each attention layer. The loss counts only the
   answer, not the question.
3. **Merge:** the matrices are folded into the original weights, so the result is a normal
   model with no extra step at inference.
4. **Compare:** each model picks the most likely of the 77 answers for 616 questions it never
   saw. The simple method gets the same training questions.

## Decisions

| Decision | Reason |
|---|---|
| A 135M model in full precision, not a larger one in 4 bits | It fits a laptop without compression, and `bitsandbytes` is built around NVIDIA GPUs |
| Compare with logistic regression | Beating the untrained model is easy. The useful question is whether fine-tuning beats the cheap option |
| Score the 77 answers instead of generating text | The model cannot answer outside the list, and the untrained model gets a fair chance |
| Loss in a JSONL file, not Weights & Biases | Anyone can read it in the repository without an account |

## Limits

- One training run with one seed. Another seed may move the result by a few points.
- Settings were not searched, so neither method is at its best.
- Times come from one laptop and depend on the hardware.

## Run it

Needs [uv](https://docs.astral.sh/uv/). The first run downloads 270 MB of open weights. No
API key is needed.

```bash
uv sync
uv run pytest
uv run python -m small_model.train
uv run python -m evaluation.benchmark
```

## License

Code is MIT. Banking77 is CC BY 4.0. See [NOTICE](NOTICE). SmolLM2 is Apache 2.0 and is
downloaded from its authors.
