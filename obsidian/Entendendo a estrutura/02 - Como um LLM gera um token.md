---
tags: [llm, attention, kv-cache]
---
# Como um LLM gera um token

## O caminho de um token
```mermaid
flowchart LR
    T[texto] --> TK[tokenizer] --> E[embedding]
    E --> L1[camada 1] --> L2[...] --> LN[camada N]
    LN --> N[norm final] --> H[lm_head: logits] --> S[softmax + sampler] --> P[próximo token]
    P -->|volta para a entrada| E
```
Cada **camada** = `norm → attention → soma → norm → MLP → soma`.

## Prefill × decode
- **Prefill:** processa o prompt inteiro de uma vez (muitos tokens → muita conta → bom uso da GPU).
- **Decode:** gera **um token por vez**. Cada token lê **todos os pesos** → preso na memória (ver [[03 - Roofline e onde vai o tempo]]).

## Attention: q, k, v
| Vetor | Papel | Analogia (biblioteca) |
|---|---|---|
| **q** (query) | o que eu procuro | a sua pergunta |
| **k** (key) | o que eu ofereço, a "etiqueta" | o título do livro |
| **v** (value) | o conteúdo que eu entrego | o conteúdo do livro |

- `wei = softmax(q · kᵀ / √head_size)` → matriz de **afinidade**.
- **Cada linha = um token olhando para cada coluna.** A linha soma 1.
- **Máscara causal:** zeros acima da diagonal → o token não vê o futuro.
- `saída = wei @ v` → mistura ponderada dos `v`.

## Multi-head e GQA
- **Multi-head:** várias attentions em paralelo, cada uma com seus q/k/v; concatena e projeta. Cada cabeça aprende um "tipo" de relação.
- **GQA:** menos cabeças de k/v que de q (Llama 3.2 1B: 32 de q, 8 de k/v) → **KV cache 4× menor**.

## RoPE (posição)
- Gira q e k por um ângulo que depende da posição → a afinidade passa a depender da **distância** entre tokens.
- Cada modelo traz `rope_theta` e às vezes `rope_scaling` no `config.json`. Errar → o modelo gera lixo.

## KV cache
- Os `k` e `v` dos tokens antigos não mudam → **guardados**.
- No decode, calcula-se só o `q` do token novo e só **a última linha** da matriz de atenção.
- Cresce a cada token: **32 KB por token** no Llama 3.2 1B (16 camadas × 2 × 8 cabeças × 64 × 2 bytes).

## Do logit ao token
1. **logits:** uma nota para cada token do vocabulário (~128 mil no Llama 3).
2. **softmax:** notas → probabilidades.
3. **sampler:** greedy, temperatura, top-k, top-p.
- Variações: **beam search** (várias sequências), **decodificação especulativa** (modelo pequeno chuta, grande confere).

## Números do Llama 3.2 1B (referência)
| | valor |
|---|---|
| parâmetros | ~1,24 B |
| hidden | 2048 |
| camadas | 16 |
| cabeças q / kv | 32 / 8 (head_dim 64) |
| vocabulário | ~128 mil |
| pesos em FP16 | ~2,5 GB |
| KV por token | 32 KB |

Ver: [[03 - Roofline e onde vai o tempo]], [[10 - Glossário]]
