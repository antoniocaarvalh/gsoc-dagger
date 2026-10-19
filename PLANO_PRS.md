# Plano dos PRs: otimizações do Datadeps

Tudo começou na branch local `otimiza-dagspec` do Dagger (a partir de `17de360`, o topo de
`upstream/aot-schedulers-rebased` em 05/10). Agora são **3 PRs**: o antigo PR B (`wait_all`) saiu em 13/10 (ver
o PR D).

## Visão geral

| PR | o que é | situação | depende de |
|---|---|---|---|
| **A** | montar o DAGSpec mais rápido (barreiras + prefetch do aliasing) | **ABERTO: #776** | nada |
| **C** | slot criado em 1 viagem (em vez de ~7) | **ABERTO: #777** | nada |
| **D** | arena por região (o "alocador AOT" do Julian), como **draft** | **ABERTO como draft: #782** (19/10). A branch `datadeps-slot-arenas` tem A + C + arena, que é o que o Julian pediu para os benchmarks do SC | A e C |

```
A (DAGSpec + prefetch) ──┐
                         ├──► D (arena, draft)
C (slot em 1 viagem) ────┘
```

---

## PR A: montar o DAGSpec mais rápido (ABERTO)

**[JuliaParallel/Dagger.jl#776](https://github.com/JuliaParallel/Dagger.jl/pull/776)**, aberto em 13/10/2026.
- Branch `datadeps-dagspec` no fork, com base `aot-schedulers-rebased` (`04a8ec2`).
- Commits:
  - `13f84364`, "Datadeps: Build DAG specs faster";
  - `f789a3f4`, "Datadeps: Fix the prefetch test without extra workers".

**O que aconteceu no CI.**
- O teste novo supunha que haveria outros workers e falhou nos jobs que rodam com `-p 0`. O segundo commit
  corrige isso, e o teste passou aqui nos dois modos.
- As outras falhas não são nossas, e o comentário no PR explica. A prova: a base pura, sem o PR, falha igual
  aqui.
  - Os testes MILP (`scheduling.jl`) dependem do tempo do resolvedor.
  - No Julia 1.10, o `lib/MetricsTracker` usa o `Base.Lockable`, que não existe nessa versão.
  - ForwardDiff ausente, nightly, DaggerWebDash e os jobs de GPU do buildkite são problemas de ambiente.

**O que muda.**
1. `scheduling.jl`: barreiras de função em `dag_add_task!`.
   - `_depends_on_dag_task`, `_push_argspecs!` e `_push_argspec!`;
   - `_foreach_arg` e `_any_arg`, com `map` sobre os argumentos tipados e `f::F where {F}`.
   - Em `queue.jl`, o acerto no cache de planos usa `dag_spec.id_to_task[id]`, que é linear.
2. `queue.jl`: `prefetch_chunk_aliasing!`. Pega o aliasing de todos os chunks remotos com 1 `remotecall_fetch`
   por worker, em paralelo.
   - Só o `DRef` vai e só o aliasing volta.
   - Cada `DRef` vai uma vez por worker, por causa do bug do MemPool.
   - Pula o MPI.

**Resultado:** matmul 4096/512 de 75 → **4,7 ms** por região, cholesky de 23 → **2,3 ms**, com 3x menos
alocações.

---

## PR C: slot em 1 viagem (ABERTO)

**[JuliaParallel/Dagger.jl#777](https://github.com/JuliaParallel/Dagger.jl/pull/777)**, aberto em 14/10/2026.
- Branch `datadeps-direct-slots` no fork, com base `aot-schedulers-rebased` (`04a8ec2`).
- Commit `81baea0e`.
- Antes de abrir, também passou no `datadeps` com `-p 0`, o modo sem workers extras que pegou o PR A no CI.

**Problema.** Criar um slot passava pelo `move_rewrap` no worker de origem, com ~7 viagens em série por slot.
Isso era ~90% do laço de lançamento no modo plano: 2,8 s de 3,4 s para 461 slots (matmul 4096/512,
RoundRobin).

**O que muda** (`aliasing.jl`):
- `direct_uninit_slot` reconhece quando o slot só precisa ser alocado. Isso vale quando:
  - o backend é Distributed;
  - é um `DenseArray` concreto;
  - não é um wrapper;
  - o `slot_may_be_uninit` permite.
- Nesse caso o principal faz as consultas ao cache e aloca com UMA viagem, que já traz o aliasing
  (`alloc_slot_with_aliasing!`).

**GPU:** pela leitura do código, o caminho novo faz a MESMA alocação do antigo: o mesmo `alloc_uninit`, que
escolhe o device sozinho (`with_context`), e o mesmo aliasing calculado no worker. Mas não foi testado em
hardware, e isso vai escrito no PR.

**Testes na base nova (13/10):** `datadeps`, os 21 arquivos de arrays e mais 6. Todos passaram.

**Resultado** (protótipo, 07/10): lançamento do RoundRobin ~30-40% mais rápido.

**Título:** `Datadeps: Allocate uninitialized slots with one round trip`. O texto do PR será mostrado ao Antonio
antes de postar.

---

## PR D: arena por região (draft)

**Ideia** (o "alocador AOT" do Julian):
- Antes do laço de lançamento, o principal reserva UM bloco de memória por worker. Nos escalonadores AOT, o
  tamanho exato sai do plano; no JIT, a arena começa com 64 KB e dobra até 64 MB.
- O principal distribui os pedaços sozinho (base + deslocamento). Assim cada slot já nasce com ponteiro e ainfo
  REAIS, sem viagem.
- No fim da região, libera a arena inteira de uma vez, em vez de uma task de free por slot.

**Quando dá erro (decisão de 13/10, "opção 1"):**
- O comportamento de erro do Dagger NÃO muda: a região lança o erro na hora, como sempre.
- A arena é liberada por uma tarefa em segundo plano, que espera as tasks da região acabarem
  (`free_region_arenas_when_done!`).
- Por isso o antigo PR B saiu. Ele mudava o `wait_all` e podia transformar falhas no MPI em travamentos
  silenciosos.

**O que muda:**
- `aliasing.jl`:
  - os tipos `ArenaRef{T,N}`, `SlotArena`, `SlotPool` e `RegionSlotArenas`, e o `DATADEPS_REGION_ARENAS`;
  - o campo `slot_pool`;
  - as funções `_arena_slot!`, `_arena_with_room!`, `reserve_slot_arenas!`, `prefill_slot_pool!`,
    `free_region_arenas!` e `free_region_arenas_when_done!`;
  - o lado do worker, com `Libc.malloc`/`free`;
  - os métodos de `ArenaRef`.
- `queue.jl`: o `spawn_datadeps` libera as arenas (na hora se deu certo, em segundo plano se deu erro), mais o
  `prefill_slot_pool!` e o laço de liberação.
- `hierarchical.jl`: o prefill por partição e o epílogo.
- `memory-spaces.jl`: o `@assert` aceita `ArenaRef`.

**Testes da opção 1 (13/10, versão completa):**
- `datadeps` passou com e sem workers extras;
- num erro no meio da região, o erro aparece na hora e 0 arenas ficam vivas, nos modos plano e hierárquico;
- a arena dá erro 0 nos 4 modos.

**Falta:** rodar `datadeps` + arrays com A+C+D na base nova antes de abrir.

**Resultados** (N=4096, B=512, 4 workers x 2 threads, tempo da região inteira):

| carga | modo | escalonador | original | arena |
|---|---|---|---|---|
| matmul | plano | RoundRobin | 3,3 s | **1,97 s** (lançamento 3 s → 0,17 s) |
| matmul | plano | Greedy | 1,50 s | **1,31 s** |
| matmul | hierárquico | RoundRobin | 1,67 s | **1,19 s** |
| matmul | hierárquico | Greedy | 1,49 s | 1,49 s |
| cholesky | os 4 modos | — | — | **14 a 34% mais rápido** |
| lu | plano | RoundRobin | 4,50 s | **3,84 s** (-15%) |
| lu | os outros 3 | — | — | igual (sem regressão) |

**Riscos a dizer no PR / perguntar ao Julian:**
- **Pico de memória:** os slots só são liberados no FIM da região (antes, cada um saía quando deixava de ser
  usado). Em problemas grandes, perto do limite de RAM, isso pode estourar. É um argumento para a arena ser
  **opcional**.
- **GPU:** não está coberta (só `Array` de tipos `isbits` na CPU).

**Título:** `Datadeps: Carve slots out of per-region arenas`. O texto será mostrado ao Antonio antes de postar.

---

## Os patches (pasta `prs/`)

`PR_A.patch`, `PR_C.patch` e `PR_D.patch`. Os antigos, que tinham o B, estão em `prs/antigos_com_B/`.

O que foi conferido (13/10):
- **A + C + D em sequência dão EXATAMENTE a versão completa** testada, byte a byte;
- o **PR_A.patch é idêntico ao código do PR #776**, já com a correção do teste;
- A e C aplicam sozinhos na base nova (`04a8ec2`), e o D aplica por cima dos dois.

## Como os PRs são abertos

Os textos (commits e descrição) são mostrados no chat ANTES de postar:
- **sem nenhuma menção a IA**, sem linha de co-autoria;
- com frases longas e corridas;
- no estilo dos commits do repo: `Área: Verbo no imperativo...` e parágrafos explicando o motivo e os números.

A base é **`aot-schedulers-rebased`** (não `master`).

## Issues para abrir à parte (bugs que JÁ EXISTEM no Dagger, confirmados no original)

1. **MemPool:** o `serialize` do `DRef` ignora o `serialize_cycle_header`, então o mesmo `DRef` duas vezes numa
   mensagem corrompe o stream.
2. **Task que devolve o próprio argumento** (ex.: `x -> (x .+= 1; x)` com `InOut`): o resultado aponta para o
   slot, que a região libera. Ler o resultado depois da região derruba o worker (`EXCEPTION_ACCESS_VIOLATION`).
   Testado em 13/10: acontece igual no original e no modificado.
3. **Timeline:** o `LogMove` (`src/sch/Sch.jl:2242`) guarda o slot, e buscar os logs depois da região derruba o
   worker. Também acontece igual nas duas versões.
4. **Só comentar com o Julian:** a corrida de conexão do Distributed com `lazy=true`.

## Ainda não está pronto para reportar

- O script `outras_cargas.jl` travava no Cholesky nas DUAS versões. A causa não foi achada (não era o
  `collect`).
