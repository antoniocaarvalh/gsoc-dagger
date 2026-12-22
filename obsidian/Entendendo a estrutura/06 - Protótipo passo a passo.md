---
tags: [prototipo, plano]
---
# Protótipo passo a passo

Cada passo tem um **"pronto quando"** testável.

- [ ] **1. Ler o modelo do HF**
  - `config.json`, `model.safetensors`, `tokenizer.json` (conferir antes o que o Transformers.jl já faz)
  - *Pronto quando:* os nomes e as formas dos tensores batem com o `config.json`.
- [ ] **2. Forward em Julia puro, na CPU**
  - embedding → 16 camadas → logits, sem Dagger, sem GPU (referência: llama2.c, Jjama3.jl)
  - *Pronto quando:* os logits batem com o PyTorch/Transformers no mesmo prompt (diferença pequena).
- [ ] **3. Gerar texto**
  - sampler (greedy, temperatura, top-p) + KV cache
  - *Pronto quando:* gera texto coerente e o KV cache dá o mesmo resultado que recalcular tudo.
- [ ] **4. Na GPU, portável**
  - kernels em KernelAbstractions (matvec, RMSNorm, RoPE, attention GQA, softmax)
  - *Pronto quando:* roda em pelo menos 2 fabricantes com o mesmo código.
- [ ] **5. Medir antes de usar o Dagger**
  - ms por token × "bytes ÷ banda" (ver [[07 - Como medir]])
  - *Pronto quando:* existe a barra de tempo por token e a % da banda.
- [ ] **6. Executor A com o Dagger**
  - poucas tasks grossas por token; depois 2 GPUs em pipeline
  - *Pronto quando:* ~50 tok/s numa GPU e o custo do Dagger < ~10% do token.
- [ ] **7. Comparar**
  - contra llama.cpp e Julia puro, no mesmo hardware
  - *Pronto quando:* tabela com tok/s e % da banda por dispositivo.

> [!tip] Ordem
> Primeiro **certo** (passos 1–3), depois **portável** (4), depois **medido** (5), só então **distribuído** (6).
