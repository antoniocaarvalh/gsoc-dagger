---
tags: [inference-engine, dagger, mapa]
criado: 2026-12-17
---
# Entendendo a estrutura

> [!abstract] Em uma frase
> Uma **inference engine de LLM portável e heterogênea** sobre o **Dagger.jl**: você aponta para um modelo do Hugging Face e ele roda em NVIDIA, AMD, Intel, Apple e em várias máquinas, sem reescrever código, a ~50 tokens/s.

## Como as notas se ligam

```mermaid
flowchart TD
    A[01 - O problema e o objetivo] --> B[02 - Como um LLM gera um token]
    B --> C[03 - Roofline e onde vai o tempo]
    C --> D[04 - O Dagger]
    D --> E[05 - Arquitetura do primeiro protótipo]
    E --> F[06 - Protótipo passo a passo]
    F --> G[07 - Como medir]
    E --> H[09 - Ideias do Alfredo]
    A --> I[08 - FAPESP x GSoC]
    J[10 - Glossário]
    K[11 - Estudo e recursos]
    L[12 - Perguntas em aberto]
```

## Notas
1. [[01 - O problema e o objetivo]]
2. [[02 - Como um LLM gera um token]]
3. [[03 - Roofline e onde vai o tempo]]
4. [[04 - O Dagger]]
5. [[05 - Arquitetura do primeiro protótipo]]
6. [[06 - Protótipo passo a passo]]
7. [[07 - Como medir]]
8. [[08 - FAPESP x GSoC]]
9. [[09 - Ideias do Alfredo]]
10. [[10 - Glossário]]
11. [[11 - Estudo e recursos]]
12. [[12 - Perguntas em aberto]]

> [!warning] Status
> Nada da arquitetura está decidido. Isto é um **primeiro desenho** para entender a estrutura, não um plano fechado.
