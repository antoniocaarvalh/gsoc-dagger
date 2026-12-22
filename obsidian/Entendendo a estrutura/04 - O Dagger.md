---
tags: [dagger, runtime]
---
# O Dagger

## O que é um runtime
O "chef de cozinha" entre o código e o hardware: recebe as tasks, vê dependências, escolhe quem executa, leva os dados e avisa quando termina.

## O Dagger.jl
- Runtime de **tasks** em Julia (AMT): o programa vira um **grafo de tasks**.
- **Escalonador:** decide onde cada task roda (CPU, GPUs de fabricantes diferentes, várias máquinas).
- **Processadores e scopes:** CUDA, ROCm, Intel, Metal, OpenCL já existem como extensões (`ext/`).
- **Datadeps:** `spawn_datadeps` com `In` / `Out` / `InOut` resolve dependências de tasks que mexem nos dados no lugar.
- **Backends:** Distributed.jl e MPI.

## Processador novo = poucas funções
```julia
struct MeuProc <: Dagger.Processor ... end
Dagger.execute!(p::MeuProc, f, args...)        # como rodar
Dagger.move(from, to::MeuProc, x)              # como levar os dados
Dagger.iscompatible_func(p::MeuProc, opts, f)  # o que ele sabe rodar
Dagger.add_processor_callback!(...)            # registrar
```

## O custo medido (o maior risco para os 50 tok/s)
| | por token (40 tasks) |
|---|---|
| Julia puro | 2,8 ms |
| Datadeps | ~120 ms |

- Task vazia no processo principal: **~55 µs** (na faixa dos melhores runtimes).
- Task num worker: **~900 µs a 1 ms** → 3 idas e voltas de ~124 µs.
- Os processos ficam ~95% **parados**: o custo é **latência**, não CPU.
- Uma das idas e voltas é o `isopen(return_queue)` no laço do worker → candidato a PR pequeno.

## Consequência para a engine
> [!important]
> **Cada kernel não pode ser uma task.** Tasks do Dagger = estágios grossos (grupos de camadas por dispositivo). Dentro da task, os kernels rodam direto.
> 5 a 10 tasks × 55 µs ≈ 0,3–0,5 ms → cabe nos 20 ms.

Ver: [[05 - Arquitetura do primeiro protótipo]]
