# Lab: fine-tuning com LoRA

## 1. Previsão (antes de rodar)

| # | pergunta | meu palpite | por quê |
|---|---|---|---|
| 1 | Qual a acurácia do modelo base, sem treino, entre 77 opções? | | |
| 2 | E depois do LoRA, com 30 exemplos por intenção? | | |
| 3 | O modelo treinado ganha de embeddings + regressão logística? | | |

## 2. Mão na massa

As duas ficam em `src/small_model/lora.py`. A docstring traz as regras.

1. `mask_prompt`: com o que o modelo aprende?
2. `merged_weight`: o que o LoRA soma ao peso original?

Teste: `uv run pytest`

## 3. Experimento

```bash
uv run python -m small_model.train --max-steps 5   # só para ver se roda
uv run python -m small_model.train
uv run python -m evaluation.benchmark
```

## 4. Previsão x realidade

| # | palpite | real | o que eu não tinha considerado |
|---|---|---|---|
| 1 | | | |
| 2 | | | |
| 3 | | | |

## 5. Explique com suas palavras

- Por que mascarar a pergunta na loss?
- Quando vale a pena fazer fine-tuning em vez de usar a opção simples?
