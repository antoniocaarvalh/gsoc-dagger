# Graph Report - gsoc-dagger  (2026-10-26)

## Corpus Check
- Corpus is ~21,369 words - fits in a single context window. You may not need a graph.

## Summary
- 359 nodes · 454 edges · 26 communities (20 shown, 6 thin omitted)
- Extraction: 92% EXTRACTED · 8% INFERRED · 0% AMBIGUOUS · INFERRED: 37 edges (avg confidence: 0.86)
- Token cost: 211,572 input · 0 output

## Community Hubs (Navigation)
- PRs, CI e bugs conhecidos
- Escopo GSoC, Datadeps e RMA
- Alocador AOT, arena e leituras RMA
- DAGSpec, aliasing e decode
- Chamada ao Jev (jev.jl)
- Benchmark do DAGSpec
- Limite do Greedy
- Escalonador Jev
- Decomposição do decode
- Overhead do decode
- Baseline de cópias
- Tempo de lançamento
- Perfil do build
- Perfil do lançamento
- Tempo de decisão
- Cronômetro de fases
- Custo por task
- Teste do Jev
- Análise das decisões
- Contagem de mensagens
- Perfil da task remota
- API de RMA no MPI.jl
- Regras do graphify
- Pegadinhas e medição justa
- Setup do ambiente
- Tiles não contíguos no Rget

## God Nodes (most connected - your core abstractions)
1. `One-sided RMA in Datadeps (with Felipe)` - 14 edges
2. `PR D: Carve slots out of per-region arenas (#782 draft)` - 12 edges
3. `PLANO_PRS.md Datadeps optimization PR plan` - 11 edges
4. `Per-region slot arena (AOT allocator level 2)` - 10 edges
5. `Eight-lesson RMA study plan (windows, ops, sync, memory model, progress, runtimes)` - 10 edges
6. `JevScheduler` - 9 edges
7. `DAGSpec build optimization (75.2 -> 4.7 ms matmul)` - 8 edges
8. `ESTUDO_RMA.md MPI RMA study plan` - 8 edges
9. `Dagger.datadeps_schedule_task()` - 7 edges
10. `Plan to split work into small PRs (DAGSpec, prefetch, slot+pool, arena draft)` - 7 edges

## Surprising Connections (you probably didn't know these)
- `Dagger.jl` --semantically_similar_to--> `Dagger.jl AMT runtime (tasks, dataflow DAG, scheduler)`  [INFERRED] [semantically similar]
  CLAUDE.md → contexto/CLAUDE_do_Dagger.md
- `Julian Samaroo (@jpsamaroo)` --semantically_similar_to--> `Julian Samaroo (core maintainer, GPU/distributed)`  [INFERRED] [semantically similar]
  CLAUDE.md → contexto/CLAUDE_do_Dagger.md
- `Datadeps (spawn_datadeps In/Out/InOut)` --semantically_similar_to--> `Datadeps in-place task dependencies`  [INFERRED] [semantically similar]
  CLAUDE.md → contexto/CLAUDE_do_Dagger.md
- `GSoC 2027 scope (LLM kernels, MPI/NCCL/NVSHMEM measurement, comparison)` --semantically_similar_to--> `GSoC 2027 LLM inference scope (kernels, backends, comparison)`  [INFERRED] [semantically similar]
  CLAUDE.md → contexto/CLAUDE_do_Dagger.md
- `Felipe Tome (@fda-tome)` --semantically_similar_to--> `Felipe Tome (main mentor, Datadeps/MPI roadmap owner)`  [INFERRED] [semantically similar]
  CLAUDE.md → contexto/CLAUDE_do_Dagger.md

## Import Cycles
- None detected.

## Hyperedges (group relationships)
- **Evolution of slot allocation: 7 trips -> 1 trip -> pool -> arena -> lazy virtual slot** — ideias_generate_slot, ideias_direct_slot_one_trip, ideias_slot_pool, ideias_slot_arena, ideias_lazy_virtual_slot [EXTRACTED 1.00]
- **Prior art for avoiding remote allocation waits** — ideias_symmetric_heap, ideias_realm_deferred_allocation, ideias_starpu_data_management, ideias_cuda_graphs_private_pools, ideias_pytorch_caching_allocator [EXTRACTED 1.00]
- **MPI RMA reading list for one-sided Datadeps** — ideias_using_advanced_mpi, ideias_hoefler_rma_mpi3, ideias_enccs_intermediate_mpi, ideias_eijkhout_art_of_hpc, ideias_mpi_4_1_standard, ideias_casper, ideias_fompi, ideias_dart_mpi, ideias_oshmpi [EXTRACTED 1.00]
- **Datadeps optimization PR stack (A + C -> D arena)** — plano_prs_pr_a, plano_prs_pr_c, plano_prs_pr_d, claude_pr_782, claude_aot_schedulers_rebased [EXTRACTED 1.00]
- **One-sided RMA design for Datadeps (dynamic window, passive epoch, Rget, consistency)** — estudo_rma_dynamic_window, estudo_rma_passive_target_epoch, estudo_rma_rget_batching, estudo_rma_win_sync_consistency, estudo_rma_memoryspan_remoteptr, claude_rma_nvshmem_front [EXTRACTED 1.00]
- **Pre-existing Dagger bugs to report as issues** — plano_prs_mempool_dref_bug, plano_prs_inout_return_bug, plano_prs_logmove_bug, plano_prs_distributed_lazy_race, claude_base_lockable_julia110 [INFERRED 0.85]

## Communities (26 total, 6 thin omitted)

### Community 0 - "PRs, CI e bugs conhecidos"
Cohesion: 0.06
Nodes (41): aot-schedulers-rebased base branch (PR #756), Base.Lockable used but Julia 1.10 declared supported, CI red due to base branch (MILP tests, Julia 1.10, nightly), CLAUDE.md project context (GSoC 2027 Dagger.jl + LLM inference), Environment setup (fork clone, upstream, setup.jl, test commands), Task returning its InOut argument points to freed slot, isopen(return_queue) round trip in worker loop (src/sch/Sch.jl), Jev scheduler experiment (jev.jl, cache/respostas.jsonl) (+33 more)

### Community 1 - "Escopo GSoC, Datadeps e RMA"
Cohesion: 0.07
Nodes (32): Dagger.jl, Datadeps (spawn_datadeps In/Out/InOut), Decode runtime cost scripts (decode_overhead.jl, custo_por_task.jl...), Enzyme / Reactant front, Felipe Tome (@fda-tome), GSoC 2027 scope (LLM kernels, MPI/NCCL/NVSHMEM measurement, comparison), Remote Memory Access Programming in MPI-3 (Hoefler et al., 2015), Yan Guimaraes (+24 more)

### Community 2 - "Alocador AOT, arena e leituras RMA"
Cohesion: 0.07
Nodes (29): Julian's AOT allocator (decide address before allocating), Three levels of the AOT allocator (pool, arena, lazy slot), ArenaRef{T,N} handle, Casper (Si et al., IPDPS 2015) async RMA progress, Slow Cholesky with distribute() and worker crash (open), Julian commit 2831643 (Release a flat region's tasks at its measured launch rate), DART-MPI (Zhou et al., PGAS 2014), Distributed lazy connection race (peer has not connected) (+21 more)

### Community 3 - "DAGSpec, aliasing e decode"
Cohesion: 0.11
Nodes (16): build_aliasing_parallel (src/datadeps/hierarchical.jl), CHUNK_AINFO_MEMO (per-region aliasing memo), Control replication (Regent/Legion), Copy fusion (Julian's idea), CUDA Graphs private pools / record-and-replay launch, dag_add_task! (src/datadeps/scheduling.jl), Decode runtime overhead measurement (per-task cost 55 us local vs ~900 us remote), Greedy scheduler (EFT model) (+8 more)

### Community 4 - "Chamada ao Jev (jev.jl)"
Cohesion: 0.11
Nodes (14): HTTP, cache!(), chama_api(), chave_api(), guarda!(), Printf, Statistics, marca_fora_do_ar!() (+6 more)

### Community 5 - "Benchmark do DAGSpec"
Cohesion: 0.14
Nodes (18): blocos(), Dagger.datadeps_build_schedule!(), Dagger.datadeps_plan_informed(), Dagger.datadeps_schedule_dag_aot!(), grava(), Gravador, Base.ScopedValues, Dagger (+10 more)

### Community 6 - "Limite do Greedy"
Cohesion: 0.13
Nodes (8): gemm_local!(), Base.ScopedValues, Dagger, Distributed, LinearAlgebra, Printf, Statistics, sem_dd()

### Community 7 - "Escalonador Jev"
Cohesion: 0.18
Nodes (7): argumentos_com_dados(), Dagger.datadeps_schedule_task(), JevScheduler, nome_funcao(), processo_de(), Base.similar(), texto_tamanho()

### Community 8 - "Decomposição do decode"
Cohesion: 0.16
Nodes (10): Base.ScopedValues, Dagger, Distributed, LinearAlgebra, Printf, Statistics, junta!(), mede() (+2 more)

### Community 9 - "Overhead do decode"
Cohesion: 0.18
Nodes (10): Base.ScopedValues, Dagger, Distributed, LinearAlgebra, Printf, Statistics, junta!(), mede() (+2 more)

### Community 10 - "Baseline de cópias"
Cohesion: 0.23
Nodes (11): blocos_aleatorios(), conta_copias(), Base.ScopedValues, Dagger, Distributed, LinearAlgebra, Printf, Statistics (+3 more)

### Community 11 - "Tempo de lançamento"
Cohesion: 0.18
Nodes (9): Dagger.datadeps_schedule_dag_aot!(), Gravador, Base.ScopedValues, Dagger, Distributed, LinearAlgebra, Printf, Statistics (+1 more)

### Community 12 - "Perfil do build"
Cohesion: 0.18
Nodes (7): Base.ScopedValues, Dagger, Distributed, LinearAlgebra, Printf, Profile, Statistics

### Community 13 - "Perfil do lançamento"
Cohesion: 0.24
Nodes (10): coleta(), Base.ScopedValues, Dagger, Distributed, LinearAlgebra, Printf, Statistics, main() (+2 more)

### Community 14 - "Tempo de decisão"
Cohesion: 0.22
Nodes (9): blocos(), Base.ScopedValues, Dagger, Distributed, LinearAlgebra, Printf, Statistics, spd() (+1 more)

### Community 15 - "Cronômetro de fases"
Cohesion: 0.28
Nodes (7): Cronometro, Dagger.datadeps_plan_informed(), Dagger.datadeps_schedule_dag_aot!(), Dagger.datadeps_schedule_task(), Dagger.datadeps_uses_aot(), Medicoes, Base.similar()

### Community 16 - "Custo por task"
Cohesion: 0.25
Nodes (6): Dagger, Distributed, Printf, Statistics, mede(), mediana()

### Community 17 - "Teste do Jev"
Cohesion: 0.36
Nodes (6): copias(), dono(), pergunta_processo(), resposta_certa(), state_da_tarefa(), tarefa_matmul()

### Community 18 - "Análise das decisões"
Cohesion: 0.47
Nodes (5): abrevia(), custo(), Dagger, lugar(), paradict()

### Community 20 - "Perfil da task remota"
Cohesion: 0.33
Nodes (3): Dagger, Distributed, Profile

## Knowledge Gaps
- **123 isolated node(s):** `Dagger`, `Distributed`, `Dagger`, `LinearAlgebra`, `Statistics` (+118 more)
  These have ≤1 connection - possible missing edges or undocumented components. (Counts symbols only; 172 node(s) total have ≤1 connection when file, concept and rationale nodes are included.)
- **6 thin communities (<3 nodes) omitted from report** — run `graphify query` to explore isolated nodes.

## Suggested Questions
_Questions this graph is uniquely positioned to answer:_

- **Why does `ESTUDO_RMA.md MPI RMA study plan` connect `Escopo GSoC, Datadeps e RMA` to `PRs, CI e bugs conhecidos`?**
  _High betweenness centrality (0.017) - this node is a cross-community bridge._
- **Are the 2 inferred relationships involving `Per-region slot arena (AOT allocator level 2)` (e.g. with `Realm/Legion deferred allocation` and `One-sided RMA in Datadeps (with Felipe)`) actually correct?**
  _`Per-region slot arena (AOT allocator level 2)` has 2 INFERRED edges - model-reasoned connections that need verification._
- **What connects `Dagger`, `Distributed`, `Dagger` to the rest of the system?**
  _123 weakly-connected nodes found - possible documentation gaps or missing edges._
- **Should `PRs, CI e bugs conhecidos` be split into smaller, more focused modules?**
  _Cohesion score 0.06205673758865248 - nodes in this community are weakly interconnected._
- **Should `Escopo GSoC, Datadeps e RMA` be split into smaller, more focused modules?**
  _Cohesion score 0.07396870554765292 - nodes in this community are weakly interconnected._
- **Should `Alocador AOT, arena e leituras RMA` be split into smaller, more focused modules?**
  _Cohesion score 0.06756756756756757 - nodes in this community are weakly interconnected._
- **Should `DAGSpec, aliasing e decode` be split into smaller, more focused modules?**
  _Cohesion score 0.11231884057971014 - nodes in this community are weakly interconnected._