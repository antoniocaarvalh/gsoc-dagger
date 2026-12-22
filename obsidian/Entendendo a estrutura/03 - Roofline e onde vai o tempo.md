---
tags: [roofline, desempenho]
---
# Roofline e onde vai o tempo

## A ideia
```
desempenho possível = mínimo( teto de FLOPs/s , banda × intensidade )
intensidade         = FLOPs ÷ bytes movidos
ponto de virada     = FLOPs/s ÷ banda      (H100 ≈ 300, TPU v5e ≈ 240)
```
- **À esquerda da virada:** preso na memória → acelerar a conta não ajuda.
- **À direita:** preso na conta → aí sim kernel melhor ajuda.

## Tempo: T_math e T_comms (How to Scale Your Model, cap. 1)
- `T_math = FLOPs ÷ FLOPs/s` e `T_comms = bytes ÷ banda`
- Tempo real entre `max(T_math, T_comms)` (sobreposição perfeita) e `T_math + T_comms` (nenhuma). No máximo 2× de diferença.

## A regra de ouro
> [!important] Matmul de transformer: **intensidade ≈ batch (B)**
> Só fica preso na conta com **B > ~300** numa GPU.
> - Decode com 1 usuário: **B = 1** → totalmente preso na memória.
> - Tempo do token ≈ **bytes dos pesos ÷ banda**.
> - Llama 1B FP16: 2,5 GB ÷ 1 TB/s ≈ **2,5 ms por token**.

**Saídas:** aumentar B (batch de vários usuários) ou diminuir bytes (quantização: int8 nos pesos → virada em B ≈ 120).

## Roofline de rede
- Dividir uma matmul entre chips: o ponto de virada passa a depender da **dimensão dividida**, não do batch.
- No decode, a conta por chip é minúscula → quem manda é a **latência** de cada mensagem (32 all-reduces de 4 KB por token com TP).

## As quatro "pontes" da inferência
```mermaid
flowchart LR
    J[Processo Julia] -->|① runtime / Dagger| D[Dagger]
    D -->|② lançamento de kernel| G[GPU]
    G -->|③ banda da memória| M[pesos e KV]
    G -->|④ rede| O[outras GPUs / máquinas]
```
| Ponte | Custo | Tipo |
|---|---|---|
| ① runtime (Dagger) | ~55 µs local, ~1 ms num worker, por task | artificial: dá para encolher |
| ② lançamento de kernel | poucos µs × ~200 kernels/token | artificial: CUDA Graphs, megakernel |
| ③ banda da memória | ~2,5 ms/token (1B) | **física**: define o piso |
| ④ rede | latência por mensagem | aparece ao dividir o modelo (GSoC) |

> [!tip] Meta
> Quando o tempo do token estiver perto de "bytes ÷ banda" (só a ponte ③), a engine está boa.

## "Roofline do runtime" (ideia, não medida)
- Eixo x: trabalho de GPU por task. Rampa: tasks/s que o Dagger despacha. Teto: GPU 100%.
- `uso ≈ mínimo(100%, tasks/s × trabalho por task)`.
- Simplificação: supõe que lançar não se sobrepõe a executar. Precisa medir.

Ver: [[04 - O Dagger]], [[07 - Como medir]], [[09 - Ideias do Alfredo]]
