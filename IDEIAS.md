# Ideias guardadas (contribuições pro Dagger)

## Onde paramos (09/10/2026) — ler isto primeiro

**Estado:** tudo na branch LOCAL `otimiza-dagspec` do Dagger, SEM COMMIT. São 7 arquivos:
`src/datadeps/{aliasing,queue,scheduling,hierarchical}.jl`, `src/memory-spaces.jl`, `src/queue.jl` e
`test/datadeps.jl`. O Julian aprovou o passo A ("That sounds reasonable to me!"). Feitos depois disso:
- o estoque de slots;
- a arena (o alocador AOT dele), nos modos plano e hierárquico;
- a correção do vazamento abaixo.

**Bug que os testes acharam e foi corrigido (08/10):** se uma task da região falhava, a arena vazava.
- Por quê: o escalonador falha na hora as tasks que dependem da que falhou, então a task que liberava a arena
  nunca rodava.
- Correção:
  1. cada região registra suas arenas (`RegionSlotArenas`, um ScopedValue) e o `finally` do `spawn_datadeps`
     libera todas;
  2. o `wait_all` agora espera TODAS as tasks antes de relançar o 1º erro. Antes ele relançava no 1º erro com
     tasks ainda rodando, e liberar a arena ali seria uso depois de liberar. **Isso muda a semântica: contar ao
     Julian.**
- Teste de regressão novo: "Slot arenas are freed when a region fails".

**Testes da versão final (08-09/10):**
- Suíte INTEIRA (os 42 arquivos válidos): **24.421 ok, 0 falha, 0 erro**. Há 14 broken, que já vêm marcados no
  repo, e nenhum worker caiu.
- O MILP (`scheduling.jl:2500`) é instável e passa ao rodar de novo, no original e no modificado.
- Não dá pra testar aqui: MPI e GPU (o teste de GPU só tem 4 checagens sem hardware).
- **Desempenho em outras cargas (11/10).** Original x modificado, N=4096, B=512, 4 workers x 2 threads.
  Ambientes gêmeos em `scratchpad/env_base` e `env_mod`; script `cargas_comparacao.jl`, sob um vigia externo.
  Os valores são a média das medianas de 2 rodadas, em segundos:

  | modo | escalonador | Cholesky | LU |
  |---|---|---|---|
  | plano | RoundRobin | 1,71 -> 1,12 (-34%) | 4,50 -> 3,84 (-15%) |
  | plano | Greedy | 1,00 -> 0,73 (-27%) | 1,42 -> 1,41 (empate) |
  | hierárquico | RoundRobin | 0,97 -> 0,75 (-22%) | 1,18 -> 1,17 (empate) |
  | hierárquico | Greedy | 0,81 -> 0,69 (-14%) | 1,32 -> 1,41 (ruído) |

  - **Cholesky:** ganhou nas 2 rodadas, nos 4 casos.
  - **LU:** a ordem de execução pesava, então rodei mais 2 rodadas só de LU na ordem ABBA. No total de 4 rodadas,
    o modificado ganhou 4/4 no RR plano e 3/4 nos outros casos. A última rodada do original saiu 2x mais lenta,
    provavelmente por causa da máquina, e foi descartada. Conclusão: sem regressão; o LU ganha pouco fora do RR
    plano.
  - **Vazamento:** `confere_arena.jl` deu erro 0 e 0 arenas vivas nos 4 modos.
  - **O travamento da noite de 08/10** acontecia no script antigo (`outras_cargas.jl`) nas DUAS versões, então não
    é regressão. A causa não foi achada. NÃO era o `collect` antes do Cholesky: o Cholesky depois de `collect(A)`
    rodou normal nas duas versões.

**Próximos passos (só quando o Antonio pedir):**
1. Deixar a arena opcional (ex.: `DATADEPS_SLOT_ARENA[]`).
2. Restringir o slot em 1 viagem à CPU. Hoje ele aceita qualquer `DenseArray`, e GPU não foi testada.
3. Separar em PRs pequenos, com commits no nome do Antonio e SEM co-autoria: (1) DAGSpec, (2) prefetch,
   (3) slot em 1 viagem + estoque, (4) arena como draft.
4. Contar ao Julian:
   - o bug do MemPool (`serialize` do `DRef` ignora `serialize_cycle_header`);
   - o `LogMove` do timeline segurando slots liberados;
   - RR plano + Cholesky travando no código ORIGINAL;
   - a corrida da conexão lazy do Distributed;
   - a mudança no `wait_all`.
5. Remover o worktree `scratchpad/dagger_base` (`git worktree remove`).

**Histórico (07/10)** — feito antes do passo A (branch LOCAL `otimiza-dagspec`, SEM COMMIT; testes `datadeps` 2146 ok, `scheduling` 570 ok,
`allocations` 24/24):
1. Montagem do DAGSpec 16x mais rápida (matmul 75,2 -> ~4,7 ms; cholesky 23,4 -> ~2,3 ms):
   `src/datadeps/queue.jl` (prefetch do aliasing em lote, cada `DRef` uma vez por worker), `scheduling.jl`
   (barreiras de tipo, `f::F where {F}`), teste novo "Flat prefetch of chunk aliasing" em `test/datadeps.jl`.
2. Medição do laço de lançamento: ~90% é criação síncrona de slots (~7 viagens em série por slot), não
   overhead por task (submissões ~3-4%). Detalhes na seção 1.
3. Protótipo "slot em 1 viagem" (só `src/datadeps/aliasing.jl`): lançamento RR ~30-40% mais rápido, Greedy ~10%.

**Julian (07/10):** sugeriu olhar `jps/datadeps-region-async` (olhei: NÃO deixa a alocação assíncrona; `sync=false`
só adia write-back/frees; o `slotcache.jl` reaproveita slots entre regiões, só no hierárquico e só `identity`)
e propôs um **alocador AOT** (decidir o endereço antes de alocar; grande, mas "hugely impactful"; dá pra arrays
densos; precisa rastrear alocações em todos os espaços de memória de forma eficiente).

**Mensagem mandada/a mandar pro Julian** (proposta do passo A):
> checked jps/datadeps-region-async: it doesn't make slot allocation async, sync=false still plans/launches
> before returning (it defers write-back and frees). the slot cache there helps from the 2nd region on,
> hierarchical only. so the AOT allocator still makes sense. as a first step i'm thinking of allocating all
> slots a region needs before the launch loop, one call per worker (for AOT schedulers the plan says exactly
> how many), so the loop never waits on an alloc. then the address-before-alloc version would be the bigger
> follow-up. sounds ok?

**Passo A (quando ele responder):** depois do plano AOT, contar slots por (worker destino, tipo, tamanho); uma
chamada por worker aloca todos e devolve chunks + aliasing; `generate_slot!` tira do estoque; sobra liberada no
fim da região. JIT: repor em lotes crescentes (8, 16, 32...). Meta: lançamento RR ~1,9 s -> ~0,2-0,3 s.

**Também pendente:** commits pequenos (um por mudança, SEM co-autoria do Claude; o protótipo dá um commit só,
é só o `aliasing.jl`); contar ao Julian do bug do MemPool (`serialize` do `DRef` ignora
`serialize_cycle_header`) e da corrida de conexão lazy do Distributed; medir o lançamento no modo hierárquico;
investigar o Cholesky lento de `distribute` (seção 1).

---

As ideias abaixo vieram de conversas com o Julian em 05/10/2026. São candidatas a PR no Dagger.jl
(branch base: `aot-schedulers-rebased`, a confirmar com ele).

## 1. Cache de escalonamento JIT no Datadeps + deixar a montagem do DAGSpec mais rápida

**O que o Julian disse:** "You can just add caching directly to Datadeps" e depois
"Want to try optimizing it?".

**O que mandamos pra ele:** que faríamos o cache JIT opcional por escalonador, porque
montar o DAGSpec custa ~40-50 ms por região de matmul, contra ~0,2 ms do RoundRobin decidir.

**O que o profiler mostrou** (`perfil_build.jl`, plano do Greedy já no cache, ~55 ms por região):
- 96% do tempo está em `dag_add_task!` (src/datadeps/scheduling.jl);
- ~50% é `aliasing` → `remotecall_fetch`: uma ida e volta de rede POR BLOCO (~128 por região),
  porque a memo (`CHUNK_AINFO_MEMO`) é por região de propósito (endereços podem ser reutilizados);
- ~20% é despacho dinâmico (tipos instáveis) dentro de `dag_add_task!`.

**Plano:**
1. No caminho plano, agrupar os argumentos por worker e pedir o aliasing em lote, igual o
   `build_aliasing_parallel` (src/datadeps/hierarchical.jl) já faz no modo hierárquico
   (uma chamada por worker, em paralelo), e guardar na memo com `memoize_ainfo!`. Ganho esperado: ~25 ms.
2. Investigar o despacho dinâmico em `dag_add_task!`.
3. Implementar o cache JIT: montar o DAGSpec, procurar no cache; se achou, usar os processos
   guardados; se não, decidir task por task, anotar as escolhas e guardar no fim da região.
4. Medir antes e depois com `tempo_decisao.jl` e `baseline.jl`; escrever testes.

**Cuidados:**
- A comparação "40-50 ms contra 0,2 ms" exagera: a região inteira leva 1,5-3,3 s, então são 2-4%.
  E os escalonadores JIT provavelmente já fazem esse mesmo aliasing depois, em `distribute_task!`
  (via memo). Se for isso, o custo EXTRA do DAGSpec é menor. Precisa medir.
- A chave do cache (`equivalent_structure`) não compara onde os dados moram. Perguntamos ao
  Julian se o cache JIT deveria comparar o espaço de memória também.

**Status (05/10/2026 à noite): otimização da montagem do DAGSpec FEITA, ainda sem commit**
(branch local `otimiza-dagspec`, a partir da `aot-schedulers-rebased`; mudanças em
`src/datadeps/queue.jl` e `src/datadeps/scheduling.jl`). Julian sugeriu: "I suspect with some type
stability improvements, it can be made super fast".

| passo (micro-benchmark `bench_dagspec.jl`, plano no cache) | matmul 512 tasks | cholesky 120 tasks |
|---|---|---|
| antes                                       | 75,2 ms · 130 mil alocações | 23,4 ms · 29 mil |
| + aliasing em lote por worker               | 21,1 ms · 136 mil | 5,8 ms · 31 mil |
| + barreiras de função (tipos)               | 14,3 ms · 62 mil  | 4,6 ms · 15 mil |
| + `map` nas tuplas de argumentos tipados    | 12,1 ms · 39 mil  | 4,3 ms · 10 mil |
| + busca linear no cache (ganho ~zero)       | 11,9 ms · 39 mil  | 4,3 ms · 10 mil |

Total: matmul 6,3x mais rápido e 3,3x menos alocações; cholesky 5,4x e 2,9x.
Ponta a ponta (`tempo_decisao.jl`): Greedy matmul de 39-48 ms para 12-19 ms por região (com o PC
~1,5x mais lento nessa rodada). No Cholesky não apareceu, provavelmente porque a "decisão" inclui
esperar a cópia inicial (`cholcopy`) terminar. Falta confirmar.

Testes: `datadeps` 2138 ok; `allocations` 24/24 ok; `datadeps/scheduling` ok exceto os testes do
MILP (linhas 2440/2471/2473/2500), que TAMBÉM falham no código original (2 de 3 rodadas): são
instáveis neste ambiente (dependem das medições acumuladas; o HiGHS chegou a devolver OTHER_ERROR).
O DAGSpec montado é idêntico ao do original (conferido com `diag_milp.jl`).

**Segunda rodada (06/10/2026, madrugada): de 11,9 para ~4,7 ms no matmul.** Medido com cronômetro
por fase (o profiler do Windows amostra pouco e não vê a task esperando a rede):

| fase (matmul, plano no cache) | antes desta rodada | depois |
|---|---|---|
| prefetch: mensagem pros workers | ~5,9 ms (Chunk inteiro na ida, par Chunk+aliasing na volta) | ~1,0 ms (só o `DRef` na ida, vetor concreto de aliasing na volta) |
| prefetch: juntar candidatos | ~2,5 ms (`pair.spec.fargs` dinâmico custa 1,2 us cada) | ~1,1 ms (barreira por spec) |
| `dag_add_task!`: checagem de dependência interna | 0,40 ms | 0,015 ms (`f::F where {F}`: o Julia não especializava a closure só repassada pro `map`) |

| `bench_dagspec.jl`, plano no cache | início | 1ª rodada | **2ª rodada** |
|---|---|---|---|
| matmul 512 tasks | 75,2 ms | 11,9 ms | **4,7 ms** (16x) |
| cholesky 120 tasks | 23,4 ms | 4,3 ms | **2,3 ms** (10x) |

O prefetch saiu de `datadeps_build_schedule!` e foi pro `distribute_tasks!` (modo plano), antes de planejar,
pra QUALQUER escalonador (o laço de lançamento também precisa do aliasing; antes o RoundRobin pagava as
~128 idas e voltas sequenciais lá). Teste novo: "Flat prefetch of chunk aliasing" em test/datadeps.jl.

**Descoberta: o gargalo de verdade é o LAÇO DE LANÇAMENTO** (`tempo_lancamento.jl`, usa a média
`DATADEPS_LAUNCH_NS_PER_TASK` que o próprio Dagger mede): matmul 4096 modo plano, RoundRobin ~3,6-5,1 s
(~7-10 ms por task!) e Greedy ~2,1-2,5 s, de regiões de ~2,6-5,6 s. Montar o DAGSpec (~5 ms) virou ~0,2%.
O prefetch pra todos NÃO apareceu no lançamento (30 ms somem num laço de segundos com ±1 s de ruído).
Por que o lançamento é lento: cada bloco que precisa existir em outro worker gera chamadas remotas
SÍNCRONAS dentro do laço (`generate_slot!` -> `move_rewrap` no worker de origem -> aloca no destino;
consultas ao cache de objetos `is_stored`/`get_stored`/`set_stored!`). O código já marca isso como
`PERF(hier-3)` ("distribute_task! ... is the more expensive half").
Hipótese: essas chamadas esperam o worker ficar livre (as 2 threads dele estão em BLAS ~10 ms sem ceder).
Tentei testar subindo os workers com `-t 2,1` (uma thread interativa a mais): **teste inválido**, porque o
Julia 1.12 já dá 1 thread interativa por padrão com `-t 2` (as duas configurações eram iguais). E o ruído é
enorme: Greedy deu 0,76 s numa rodada e 1,43 s noutra, com a mesma configuração. Hipótese continua aberta.

**Contexto `PERF(hier-N)`:** no topo de `src/datadeps/hierarchical.jl` há uma lista de 4 gargalos conhecidos
do modo hierárquico, marcados no código como `# PERF(hier-N)`. O lançamento lento cai nos itens 2 (Fase 4
sequencial com dados em vários workers) e 3 (o planejamento/`distribute_task!` fica todo no processo
principal). Eles mediram num STENCIL, onde quase não há cópia ("Slot transfers are usually free here"); o
item 2 diz que compensaria sobrepor as transferências "em regiões que movem dados". O matmul é esse caso
(128-550 cópias por região). CUIDADO: medimos o lançamento no modo PLANO; falta medir no hierárquico.

**CORREÇÃO (07/10/2026): o lançamento dominar a região NÃO é novidade pro Julian.** O commit dele 2831643
("Release a flat region's tasks at its measured launch rate") já diz que o loop leva 75-90% da região, e
mediu matmul e Cholesky (não só stencil): 1,5 ms/task no matmul com tiles 256² (N=2048), 1,3 ms no Cholesky.
Nossos 4-10 ms/task foram com tiles 512² (4x mais bytes). Se o custo por task cresce com o tamanho do tile,
não é só overhead de `@spawn`: teste barato = mesma máquina, tiles 256 vs 512.

**07/10/2026 — ONDE VAI O TEMPO DO LANÇAMENTO (medido, `perfil_lancamento.jl`, instrumentação temporária
já removida; CSV em `resultados/perfil_lancamento.csv`).** Matmul modo plano, por região:

| N=4096, tiles 512 | RoundRobin | Greedy |
|---|---|---|
| `distribute_task!` inteiro | 3394 ms | 807 ms |
| criar slots (`generate_slot!` -> `move_rewrap` no worker de origem) | **2800 ms (83%)**, 461 slots x ~6 ms | **454 ms (56%)**, 128 x ~3,5 ms |
| ↳ dentro dele: consultas ao cache de objetos, do worker DE VOLTA pro mestre | 1383 x 1,1 ms = 1567 ms (3 por slot) | 384 x 0,4 ms = 159 ms |
| ↳ dentro dele: alocar no worker de destino | 461 x 1,2 ms = 545 ms | 128 x 1,6 ms = 203 ms |
| `compute_remainder_for_arg!` (quase tudo = aliasing remoto do slot novo) | 429 ms (373 ms remoto) | 294 ms (283 remoto) |
| submeter as cópias (`@spawn`) | 99 ms (500 x 0,2 ms) | 29 ms |
| submeter as tasks de usuário | 22 ms (42 us cada; `@spawn` simples = 41 us) | 13 ms |
| syncdeps + add_writer!/add_reader! (`arg_history`) | ~6 ms | ~3 ms |

Conclusões:
- **NÃO é overhead por task.** Submissões (usuário + cópias) = ~3-4% do laço. Fundir cópias economizaria no
  máximo ~100 ms (RR) / ~30 ms (Greedy). `arg_history` (hipótese 2) também não pesa (~3-6 ms).
- **É a criação SÍNCRONA dos slots: ~91-93% do laço.** Cada slot novo = cadeia de idas e voltas em série:
  mestre -> worker de origem (`move_rewrap`) -> 3x de volta ao mestre (cache de objetos mora no mestre) ->
  worker de destino (alocar) -> e depois o mestre pergunta o aliasing do slot novo (mais 1). ~6-7 viagens
  por slot, ~1 ms cada com os workers ocupados. Os bytes NÃO viajam aí (alocação sem inicializar).
- Tamanho do tile: tiles 256 vs 512 -> laço RR 1,6-2,0 s vs 2,7-2,8 s; Greedy 0,45-0,73 s vs 1,0-1,3 s.
  Cresce, mas bem menos que 4x (os bytes não viajam; cada viagem demora mais com o worker mais ocupado).

**Alavanca (a propor ao Julian):** criar o slot com UMA viagem em vez de ~7: consultar o cache de objetos no
mestre (onde ele mora) antes de sair, pedir a alocação direto ao worker de destino (sem passar pelo de
origem, no caso sem inicializar) e devolver o aliasing do slot junto. Estimativa: laço RR ~3,4 s -> <1 s;
Greedy ~0,8 s -> ~0,2-0,3 s. Cuidados: semântica do cache (views do mesmo pai compartilham slot), caminho
MPI (`remotecall_endpoint_*` têm versões MPI), wrappers (HaloArray). Depois disso: slots em lote por destino
pros AOT (o plano já diz todos os destinos).

**07/10/2026 — PROTÓTIPO "slot em 1 viagem" (FEITO, sem commit, em `src/datadeps/aliasing.jl`):**
`direct_uninit_slot` + `alloc_slot_with_aliasing!`. Só no Distributed, só pra arrays densos que podem ser
alocados sem inicializar (o tipo e o tamanho saem do `chunktype`/`domain` do Chunk). O principal consulta o
cache de objetos localmente e pede a alocação direto ao destino, que devolve o aliasing junto (vai pra memo).
Views, HaloArray, MPI e transferências seguem pelo caminho antigo.
- Correção: matmul RR/Greedy erro 0 (6/6); teste triangular (slot sem inicializar + cópia parcial) erro 0;
  `datadeps` 2146 ok + `datadeps/scheduling` 570 ok.
- A/B do lançamento (4096/512, mediana, 2 rodadas): RoundRobin 2526/3092 -> **1816/1910 ms (~30-40%)**;
  Greedy 688/797 -> 630/706 ms (~10%).
- Instrumentado: sumiram as consultas remotas ao cache, o `move_rewrap` e o aliasing remoto
  (`compute_remainder_for_arg!` 429 -> 63 ms). O que sobrou: a ÚNICA chamada remota (alocar) custa
  **~5,5 ms dentro da região, contra 0,27 ms isolada** (mesmo com o worker ocupado com BLAS; a thread
  interativa atende). Principal com `-t 4` não mudou (5,7 ms). Hipótese: a mensagem pequena fica na fila
  atrás das cópias de 2 MB (~1 GB por região) no `Distributed`.
- Efeito colateral: com o protótipo aparece "UNHANDLED TASK ERROR ... peer 3 has not connected to 4"
  (corrida de conexão LAZY do Distributed: antes a origem falava com o destino no planejamento e abria a
  conexão cedo; agora o 1o contato é nas cópias, em paralelo). Com `addprocs(...; lazy=false)`: zero erros.
  Resultados corretos nos dois casos. Vale contar pro Julian.
- Sem relação com o protótipo: Cholesky de matriz feita com `distribute(S0, ...)` (N=1024, tiles 256, RR,
  modo plano) leva ~4 min e o worker 5 cai na 3a repetição, COM e SEM o protótipo. Investigar depois.
- Bug no MemPool achado no caminho: o `serialize` do `DRef` ignora o retorno de `serialize_cycle_header`
  (o `DFuture` faz `&& return`); o mesmo `DRef` 2x numa mensagem corrompe o stream (o worker dá erro ou trava).
  O prefetch agora manda cada `DRef` uma vez só por worker.

**Próximo passo possível:** alocar slots EM LOTE (um "estoque" por worker de destino: uma chamada aloca, por
exemplo, 32 buffers do tamanho mais comum, e o `generate_slot!` vai tirando dele; o que sobrar é liberado no fim
da região). Serve pra JIT e AOT. Tiraria quase toda a 1 viagem que sobrou (RR ~1,9 s -> ~0,1-0,2 s).

**08/10/2026 — PESQUISA: como outros runtimes evitam esperar alocação remota**
- **Heap simétrico (OpenSHMEM / NVSHMEM / rocSHMEM):** cada processo tem um heap com base conhecida; o endereço
  de um objeto em outro processo = base dele + o MESMO deslocamento, calculado localmente, sem mensagem. Só a
  reserva (`shmem_malloc`) é coletiva. É o "decidir o endereço antes de alocar" do Julian, e é o NVSHMEM do GSoC.
  ([POSH](https://arxiv.org/pdf/1403.7791), [NVSHMEM memory](https://docs.nvidia.com/nvshmem/archives/nvshmem-101/api/docs/gen/api/memory.html))
- **Realm/Legion — deferred allocation:** a alocação é uma operação com evento de pré-condição; o handle existe
  na hora, a memória só quando a pré-condição dispara. Legion/StarPU rastreiam dependências por NOMES lógicos
  (regiões/handles), não por endereço; o StarPU aloca a réplica no nó que vai executar, quando o escalonador
  escolhe o nó, e deixa réplicas onde foram usadas. ([Realm deferred allocation](https://legion.stanford.edu/tutorial/realm/deferred_allocation.html),
  [Legion issue 1078](https://github.com/StanfordLegion/legion/issues/1078), [StarPU data management](https://git.microlab.ntua.gr/exa2pro/starpu-max/raw/a0bdd13f081ed1ac6a70986d3534ca6b65a1ae09/doc/doxygen/chapters/07data_management.doxy))
- **Alerta do Realm:** alocar cedo prolonga a vida do buffer (mais pico de memória); alocação que espera uma
  liberação de uma operação posterior pode travar (deadlock).

**08/10/2026 — RESULTADO DO ESTOQUE (nível 1, sem commit; `prefill_slot_pool!`/`SlotPool` em `aliasing.jl`,
chamadas em `distribute_tasks!`).** Testes: `datadeps` 2145 ok, `scheduling` 579 ok; correção matmul 6/6 e
triangular com erro 0. A/B, matmul 4096/512 modo plano, `lazy=false`, 12 regiões por variante:

| | lançamento | região inteira |
|---|---|---|
| RoundRobin original / 1 viagem / **estoque** | 3136 / 2148 / **241 ms** | 3,54 / 2,62 / **2,20 s (-38%)** |
| Greedy original / 1 viagem / **estoque** | 805 / 659 / **41 ms** | 1,51 / 1,46 / **1,52 s (igual)** |

O Greedy já era limitado pela EXECUÇÃO (contas + cópias); o lançamento acontecia em paralelo. Ganho de ponta
a ponta só onde o lançamento é o caminho crítico: muitas cópias (RR) ou regiões pequenas com tasks curtas
(ex.: decode de LLM, uma região por token — testar isso!). O tempo do pré-abastecimento está DENTRO da
medida do lançamento (colocado depois do `launch_start`).

**08/10/2026 — DÁ PRA MELHORAR O GREEDY? (`limite_greedy.jl`, com o estoque ligado)**

| | tempo |
|---|---|
| ideal: 512 multiplicações 512² nas 8 threads, sem cópia (1 mult = 4,6-5,4 ms, ~50-58 GFLOPS/thread) | 0,57 s |
| as mesmas 512 como tasks comuns do Dagger (sem Datadeps, sem cópia) | 0,91 s (+0,34 s) |
| região real Greedy / RoundRobin | 1,48 s (2,6x o ideal) / 1,96 s (3,5x) |
| task vazia do Dagger | 0,72 ms por task |
| copiar um tile de 2 MB entre workers | 1,2-1,4 ms |

Sim, tem espaço (2,6x o ideal), mas a alavanca não é mais o lançamento: (1) custo por task do escalonador
central do Dagger (0,72 ms; o Task Bench mostra que os melhores runtimes chegam a ~100 us de granularidade
mínima eficiente, METG); (2) tasks auxiliares do Datadeps (~130-170 cópias + ~130-170 frees por região, cada
uma pagando os 0,72 ms). Isso faz a FUSÃO de cópias (ideia do Julian) e a ARENA (nível 2, um free por worker em
vez de uma task por slot) voltarem a fazer sentido, agora pela execução. Longo prazo: tirar o despacho do
centro (o plano AOT já sabe a lista de tasks de cada worker; Regent/Legion fazem "control replication").
Ideia fora da caixa: implementar o Dagger no Task Bench ([paper SC20](https://arxiv.org/pdf/1908.05790),
[repo](https://github.com/QingleiCao/task-bench)) pra medir o METG dele contra Legion/PaRSEC/StarPU/Dask.

**08/10/2026 — ARENA (nível 2, a ideia do Julian; sem commit).** Handle novo `ArenaRef{T,N}` (dono, arena,
deslocamento, dims): o principal reserva uma arena por worker (AOT: tamanho exato, 1 chamada por worker; JIT: sob
demanda, começando em 64 KB ou 8 slots e dobrando até 64 MB) e monta SOZINHO o Chunk e o ainfo de cada slot
(base + deslocamento). `unwrap` no dono faz `unsafe_wrap` na arena. No fim da região: em vez de uma task de
`unsafe_free!` por slot, as syncdeps dos slots se somam e sai UMA liberação por arena (com assert de que todo slot
foi contabilizado). Verificado: arenas usadas (contador por worker) e nenhuma vazando; matmul/triangular erro 0.

| região inteira (mediana, 12 regiões, mesma sessão) | original | estoque | **arena** |
|---|---|---|---|
| RoundRobin | 3,32 s | 2,03 s | **1,97 s (-41%)** |
| Greedy | 1,50 s | 1,36 s | **1,31 s (-13%)** |
(lançamento: RR 2995 -> 172 ms; Greedy 995 -> 30 ms)

**Arena no MODO HIERÁRQUICO (08/10/2026):** `prefill_slot_pool!` em cada partição (`schedule_partition_full!`)
e no estado compartilhado (`schedule_partitions_sequential!`); no epílogo (`_hierarchical_copy_from_and_free!`)
os slots de arena entram na liberação da arena e cada estado libera as suas no fim. Cada partição só cria arena
nos espaços que o plano dela usa ("só os espaços do escopo", como o Julian pediu). Testes: `datadeps` 2147 ok,
`scheduling` 587 ok (só as 2 do MILP de sempre), `allocations` 24/24; vazamento: zero nos dois modos.

| HIERÁRQUICO, matmul 4096/512 (12 regiões) | lançamento original -> arena | região original -> arena |
|---|---|---|
| RoundRobin | 809-904 -> 70-72 ms | 1,67 -> **1,19 s (-29%)** |
| Greedy | 753-789 -> 25 ms | 1,49 -> 1,49 s (igual) |

Bug que o hierárquico revelou: o helper de teste `build_dataflow` calcula o aliasing de slots guardados nos logs
DEPOIS da região; o `unwrap` do `ArenaRef` consultava o registro de arenas (já liberada) e dava `KeyError`.
Correção: o `ArenaRef` guarda o endereço absoluto e o `unwrap` só embrulha o ponteiro (igual a um buffer
`alloc_libc_array` liberado: o aliasing responde, ler o conteúdo seria uso após liberação nos dois casos).

**Problema latente achado (reportar ao Julian):** com `timeline=true`, o worker registra `Dagger.value(arg)` no
`LogMove` (`src/sch/Sch.jl:2242`), ou seja, o PRÓPRIO array que a task recebeu; o log segura o slot depois que a
região o libera. Já acontecia com os slots antigos (blocos pequenos liberados continuam mapeados -> lixo silencioso);
com uma arena de 64 MB liberada, o worker caiu (`EXCEPTION_ACCESS_VIOLATION` em `memcpy` serializando o log) no
teste "Read-only data is copied once per space". Por isso as arenas sob demanda começam pequenas. Com tiles grandes
(>~512 KB, que o Windows devolve ao sistema no `free`) o mesmo crash deve acontecer no código ORIGINAL com timeline.

**Ideias novas da pesquisa (GPU / decode):** no GPU, `cudaFree` pode sincronizar o dispositivo (por isso o PyTorch
tem caching allocator) -> uma liberação por slot seria muito pior na GPU; a arena (ou reaproveitar entre regiões)
evita. E os "private pools" de CUDA Graphs fixam endereços pro replay: se a região se repete (plano em cache) e a
arena é reaproveitada com os mesmos deslocamentos, os ainfos dos slots ficam IGUAIS a cada token -> daria pra
gravar o lançamento inteiro uma vez e só repetir (um "CUDA Graph" do Datadeps pro decode).
([PyTorch paper](https://arxiv.org/pdf/1912.01703), [NVIDIA memory issues](https://docs.nvidia.com/dl-cuda-graph/troubleshooting/memory-issues.html))

**Três níveis pro "alocador AOT"** (do mais simples ao mais radical):
1. **Estoque** (FEITO 08/10): slots alocados em lote antes do laço; 1 viagem por worker (AOT) ou por lote (JIT).
2. **Arena por região (estilo heap simétrico + region-based memory management):** uma área grande por worker por
   região (ou reaproveitada entre regiões); o principal escolhe os deslocamentos (bump allocator) e calcula o
   endereço/ainfo sozinho; libera a arena inteira no fim (some também uma task de `unsafe_free!` por slot).
3. **Slot preguiçoso + endereço virtual (estilo Realm/StarPU):** o planejador NÃO precisa do endereço real. Um
   slot recém-alocado não se sobrepõe a nada no destino, então o ainfo dele pode ser o ainfo da ORIGEM deslocado
   pra uma faixa virtual única (ex.: id do worker de origem nos bits altos) — preserva a sobreposição entre views
   do mesmo pai e nunca colide com memória real. O slot vira uma task "alocar no destino" (uma `DTask` cujo
   resultado é o Chunk), que as cópias e a task do usuário recebem como argumento. Zero viagens no planejamento;
   a alocação acontece em paralelo nos workers, só quando a cópia vai rodar (vida curta, como o Realm recomenda).
   Mudança grande: hoje muita coisa assume que o slot já é um `Chunk` no planejamento.

**Próximas ideias:**
- Modo hierárquico (o PADRÃO): `build_aliasing_parallel` manda a mesma mensagem pesada e joga fora o
  `ArgumentWrapper` que volta (já casa pela posição). Devolver só o aliasing: ~25% mais rápido nessa troca
  (medido: 5,9 -> 4,5 ms); mandar só `DRef` pros args que são Chunk puro: ~3x.
- Lançamento: gerar os slots/cópias de forma assíncrona ou em lote, em vez de síncrona por bloco.

**O cache JIT no Datadeps (ideia do Julian) vale a pena?** Só pra escalonador JIT CARO (hoje, o Jev):
Jev ~110 ms/região -> ~5 ms (~4% de uma região de ~2,6 s). Pro RoundRobin PIORARIA (decide em ~0,2 ms,
montar o DAGSpec pra consultar o cache custa ~5 ms), então tem que ser opcional. Pro Greedy nada muda (já é
AOT com cache). Riscos: (1) JIT que olha a carga atual decidiria diferente a cada vez, e o cache travaria a
1ª decisão; (2) o cache não compara ONDE os dados estão (perguntamos ao Julian, sem resposta ainda).
Conclusão: útil pra fechar o experimento do Jev com números justos; pro Dagger em geral o lançamento vale mais.
Levar as duas opções pro Julian e deixar ele escolher.

## 2. Deixar o modo hierárquico mais inteligente

**O que o Julian disse:** "when we choose to do hierarchical scheduling, we lose some useful
information. I'm open to improvements that make hierarchical smarter while still maintaining its benefits."

**O que se perde** (`partition_dag` em src/datadeps/hierarchical.jl): cada task vai pro processo que
um plano AOT escolheu; sem plano (escalonadores JIT), vai pro processo com mais dados dela.
Um escalonador JIT não tem voz na escolha do processo, e a regra "quem tem mais dados" ignora a carga.

**Ideias:**
1. Afinidade com noção de carga: se o processo dono já está cheio, mandar pro segundo melhor.
2. Gancho pra escalonadores JIT escolherem o processo nessa etapa (com cache por padrão, sai barato).

**Primeiro passo:** medir o caso em que o hierárquico perde (dados concentrados num worker):
`DISTRIBUICAO=concentrada AMOSTRAS=3 julia --project=. -t 2 baseline.jl 4096 512 true|false ...`
Resultado (05/10/2026, blocos de 512, tudo no worker 2): o hierárquico NÃO perdeu feio, porque
nenhum escalonador espalhou o trabalho, nem o Greedy no modo plano. Todos rodaram ~tudo no worker 2
(matmul ~2,5 s contra ~1,5 s com os dados espalhados). Copiar um bloco de 2 MB é caro demais perto
de uma task de ~10 ms. Única diferença: Greedy no Cholesky foi 0,63 s (plano) contra 0,81 s
(hierárquico), com as mesmas 2 cópias, ou seja, não é escolha de processo. Só 3 medições.

Resultado com blocos de 1024 (tudo no worker 2, 3 medições): AQUI A PERDA APARECE no matmul.
- Modo plano, RoundRobin (espalha "sem pensar", 99 cópias): 1,53 s. Foi o mais rápido de todos.
- Modo hierárquico, RoundRobin (tudo no dono dos dados, 0 cópias): 2,47 s, ou seja, 1,6x mais lento.
- Greedy: 1,93 s no hierárquico (31 cópias) e 2,21 s no plano (0 cópias). Ele não percebe que vale espalhar.
- Oráculo (só minimiza cópias, igual às instruções do Jev): 2,10 s no plano, empilha tudo no worker 2.
- No Cholesky, o Greedy foi o melhor nos dois modos (~0,47 s). O RoundRobin no plano foi pior (0,66 s).

Conclusões: (1) o hierárquico perde mesmo quando espalhar compensa, o que dá evidência pra ideia de
afinidade com noção de carga; (2) o Greedy também não enxerga isso (o modelo EFT dele erra a conta
aqui), o que é outra possível melhoria; (3) instruções que só falam de cópias (Oráculo, Jev) erram
nesse regime, então o Jev precisaria receber informação de carga.

## 3. O Jev realmente pode melhorar o Dagger? (avaliação honesta, 06/10/2026)

**Como escalonador task por task, provavelmente não.** Ele EMPATA com o Greedy (165/166 decisões iguais ao
oráculo), e o Greedy é uma conta grátis, determinística, sem rede. O Jev custa latência (~650 ms por pergunta
nova), dinheiro, depende de rede (o provedor bloqueia a API: precisa de VPN) e as respostas podem variar (ruim
no MPI). E o que ele faz bem é seguir uma regra que nós escrevemos no prompt; regra escrita em prompt dá pra
escrever em código.

**Onde ele poderia ganhar:** casos em que a regra é difícil de escrever. Achamos um (dados concentrados,
blocos de 1024: espalhar compensava e o Greedy não espalhou), mas o Jev com o prompt atual também empilhou.

**Onde tem mais futuro** (das ideias mapeadas no início):
1. Estimativa inicial de custo: hoje o Dagger chuta 1 s pra toda task que nunca rodou (`src/sch/util.jl`).
   Um palpite tipo "gemm 512x512 ~ 10 ms" é fácil de medir. **Começaria por esta.**
2. Escolher a estratégia da região inteira (opção 3 do Julian): uma pergunta por região, não por task.
3. Verificar anotações `In`/`Out`/`InOut` (erro nelas = bug silencioso; ler código é onde IA é boa).

O experimento já valeu mesmo empatando: mostrou que a integração funciona e levou à otimização do DAGSpec,
que ajuda o Dagger com ou sem Jev.

## 4. Datadeps "estático" para regiões pequenas que se repetem (decode) — frente 1, desde 19/10/2026

A ideia 3 do Julian ("compilar estaticamente programas Datadeps para rodarem bem em problemas pequenos, pulando
o despacho dinâmico"). Também conversa com o GSoC: no decode de LLM, se o custo do runtime domina, ele
esconde a diferença entre MPI, NCCL e NVSHMEM. A outra frente (Enzyme/Reactant, que o Felipe destacou) espera
a direção do Yan.

**Sintoma** (`decode_overhead.jl`): 1 token = 1 região com 8 camadas x (4 matvec + 1 junção) = 40 tasks, em 4
workers.

| | por token |
|---|---|
| Julia puro | 2,8 ms |
| Dagger sem Datadeps | 46 ms |
| Datadeps (plano RR/Greedy, hierárquico) | 120-140 ms |

- Com D=16 (conta ~0) dá o mesmo, então é tudo custo do runtime.
- O lançamento já é pequeno: ~150 us por task.

**Diagnóstico** (`decode_decomposicao.jl`, D=16):

| | tempo |
|---|---|
| região vazia | 0,05 ms |
| cadeia L=1/2/4/8 | 19/34/62/127 ms, ou seja 2,6 ms fixos + 15 ms por camada |
| sem cadeia | 57 ms (metade) |
| sem cópias | 65 ms (metade) |
| Dagger puro, 40 tasks em cadeia | 71 ms (~1,8 ms por salto) |
| Dagger puro, 40 tasks independentes | 41 ms (~1 ms por task) |

Ou seja: piso de ~1 ms por task, somado ao longo da cadeia, e as cópias contam como tasks.

**Por que ~1 ms por task** (`custo_por_task.jl`, `conta_mensagens.jl`, `perfil_task_remota.jl`):
- Uma mensagem de ida e volta entre processos custa ~124 us.
- Uma task vazia NO PRÓPRIO principal custa 55 us (108 us em cadeia): o escalonador em si é rápido, na faixa
  dos melhores runtimes (Task Bench, ~100 us).
- NUM WORKER, a mesma task custa ~900 us (1,2 ms em cadeia).
- Contagem: 3 idas e voltas por task.
  - mandar: `remotecall_wait(do_tasks)`;
  - devolver: `put!` no `RemoteChannel`;
  - **`isopen(return_queue)`**: o laço do worker (`start_processor_runner!`, `src/sch/Sch.jl`) pergunta a cada
    volta se o canal remoto está aberto, e no Distributed isso é uma ida e volta até o dono
    (`isopen(rr::RemoteChannel) = call_on_owner(isopen_ref, rr)`).
- O perfil mostra os dois processos ~95% PARADOS (`poptask`), então o custo é LATÊNCIA (mensagens e acordar
  tasks/threads), não CPU.
- No Windows o perfilador só amostra a cada ~15 ms, então os números do perfil são grosseiros.

**Consequência para a ideia:** "gravar e repetir" tem que tirar o principal do caminho de cada task. A
proposta:
- mandar o plano gravado UMA vez para cada worker;
- os workers executam e trocam dados/sinais direto entre si (como o dynamic tracing do Legion e os CUDA
  Graphs).

O alvo é sair de ~1 ms por task (3 viagens) para perto dos ~55 us locais.

**Candidato a PR pequeno (antes da ideia grande):** trocar o `while isopen(return_queue)` do runner por uma
checagem local. Seria ~124 us a menos por task remota, ~13%. Antes, conferir quem fecha o canal e como o
runner percebe o fim (`istate.done[]`, erro no `put!` com o canal fechado).

## 5. RMA one-sided no Datadeps (com o Felipe) — estudo, desde 21/10/2026

O plano de estudo e as aulas estão em `ESTUDO_RMA.md`. Aqui ficam as fontes e o que já foi conferido.

**Conferido no código (21/10/2026):**
- O `ext/MPIExt.jl` só usa two-sided (`MPI.Isend`/`MPI.isend`); não há RMA ainda.
- O MPI.jl não tem wrapper de alto nível para `Win_lock_all`/`Win_unlock_all`, `Win_flush_all`/
  `Win_flush_local`, `Rget`/`Rput`, `Win_allocate` nem PSCW: só a camada crua (`MPI.API.*`). Candidato a PR
  pequeno no MPI.jl.

**Fontes principais:**
- Livro recomendado pelo Felipe (23/10/2026): Gropp, Hoefler, Thakur, Lusk, *Using Advanced MPI: Modern Features
  of the Message-Passing Interface*, MIT Press 2014 (<https://ieeexplore.ieee.org/servlet/opac?bknumber=6981848>);
  o capítulo 3 é a introdução ao RMA, e é a leitura principal das aulas do `ESTUDO_RMA.md`.
- Hoefler et al., "Remote Memory Access Programming in MPI-3", ACM TOPC 2015
  (<https://www.unixer.de/publications/index.php?pub=201>).
- Curso "Intermediate MPI" da ENCCS, episódios de one-sided (<https://enccs.github.io/intermediate-mpi/>).
- Eijkhout, *The Art of HPC* vol. 2, "MPI topic: One-sided communication"
  (<https://theartofhpc.com/pcse/mpi-onesided.html>).
- Padrão MPI 4.1, capítulo 13 (<https://www.mpi-forum.org/docs/mpi-4.1/mpi41-report/node306.htm>).

**Outros runtimes e implementações (para sair da caixinha):**
- Casper (Si et al., IPDPS 2015): progresso assíncrono para RMA com processos "fantasmas" que fazem o MPI
  andar pelo dono (<https://www.mcs.anl.gov/project/casper/contributor-docs/>).
- foMPI (Gerstenberger, Besta, Hoefler, SC13): protocolos sem buffer para implementar o RMA do MPI-3 em
  escala (<https://arxiv.org/abs/2001.07747>).
- DART-MPI (Zhou et al., PGAS 2014): runtime PGAS inteiro em cima do RMA do MPI-3; operações bloqueantes
  empatam com o MPI e as não bloqueantes custam ~100 ns a mais por operação
  (<https://arxiv.org/abs/1507.01773>).
- OSHMPI (Hammond, Ghosh, Chapman, OpenSHMEM 2014): OpenSHMEM implementado com RMA do MPI-3, usando o modelo
  de memória unified e janelas de memória compartilhada dentro do nó; é a ponte para o NVSHMEM
  (<https://dx.doi.org/10.1007/978-3-319-05215-1_4>, <https://github.com/jeffhammond/oshmpi>).

## 6. Pesquisa de artigos para a Inference Engine (13/12/2026)

O levantamento completo, com ~70 trabalhos de 2024 a dez/2026 (OSDI, SOSP, NSDI, ASPLOS, MLSys, FAST, SC,
ICLR, NeurIPS…) e as ideias que podem virar algo novo, está em `PESQUISA_INFERENCIA.md`. Ali também estão o
mapa de decisões de arquitetura (seção 16) e uma tabela do que o HPC traz para a inferência (seção 15). Aqui
ficam só as ligações com as seções acima.

**Com a seção 4 (Datadeps estático):**
- Os megakernels são a versão extrema do "gravar e repetir". O MPK (OSDI'26) compila o modelo num grafo de
  tasks por SM e roda esse grafo com um runtime dentro do kernel, um "Dagger dentro da GPU". O megakernel da
  Hazy Research para o Llama-1B usa ~78% da banda da H100 em batch 1.
- Todos são só NVIDIA; um executor persistente portável (KA), gerado da região gravada, seria novo.
- O PyGraph mostra que um terço dos CUDA Graphs piora o desempenho: gravar e repetir precisa de critério de
  custo-benefício.
- O AutoMegaKernel valida o cronograma estaticamente (sem deadlock nem condição de corrida), o que casa com as
  dependências que o Datadeps já conhece.
- A métrica METG do Task Bench (custo por task abaixo de ~100 µs) serve para medir o Dagger no decode.
- O SHIP da Groq (MLSys'26) pré-agenda a execução inteira: é argumento a favor dos AOT schedulers do Julian.
- ★ **O Apophenia (ASPLOS'25) é o trabalho mais próximo desta seção.**
  - Ele acha sozinho os trechos que se repetem no fluxo de tasks do Legion e reaproveita a análise de
    dependências gravada, sem o programador marcar nada.
  - No Legion, o tracing derruba o custo por task de ~1 ms para ~100 µs; o nosso custo por task remota também
    é ~1 ms.
  - É o caminho para um Datadeps estático **automático** (ideia 0.11 do `PESQUISA_INFERENCIA.md`).
    <https://arxiv.org/abs/2406.18111>
- O Kitsune (TACO'25) e o SubGPU pipelining (NVIDIA, 2026) organizam o trabalho fino dentro da própria GPU.
  Isso reforça que as tasks do Dagger no decode devem ser grossas (estágios), e não uma por kernel (ideia
  0.12).
- O Diffuse (ASPLOS'25, do grupo do Legion) funde tasks e kernels automaticamente e acelera 1,86× em média.
  É o caminho para o Dagger escolher sozinho o tamanho das tasks.
- As três arquiteturas candidatas da engine (tasks grossas, região gravada e repetida, executor persistente)
  estão desenhadas em `desenhos/` e descritas no `PESQUISA_INFERENCIA.md` (seção 16.12).

**Com a seção 5 (RMA):**
- O KVDirect e o conector NIXL do vLLM transferem o KV puxando (pull/READ), o mesmo papel do `MPI_Rget`.
- O fabric-lib (Perplexity, MLSys'26) fecha transferências com um contador de conclusão que não depende da
  ordem, uma ideia para fechar a época sem barreira.
- O NCCL 2.28 ganhou API de dispositivo, memória simétrica e GIN (RDMA iniciado pela GPU), copiando o
  NVSHMEM ("Demystifying NVSHMEM", 2026), e o DeepEP trocou o NVSHMEM pelo GIN.
- A UMD (SC'25, arXiv 2511.09557) mediu que o MPI vence o NCCL entre nós para mensagens de 256 KB a 1 MB, e
  que um all-reduce NVSHMEM iniciado pela GPU chega a 1,9× do NCCL no decode. É o trabalho mais próximo do
  GSoC.

**Com a apresentação "Computação heterogênea na DE1-SoC" (trabalho de um professor da USP; ARM + cluster Snitch, 14/12/2026):**
- É a mesma pergunta do Dagger: compensa mandar o trabalho para outro processador, contando o caminho até lá?
  Lá, o kernel com SSR fica 6,08× mais rápido, mas a aplicação só 1,28×; com 64 repetições por job, 5,49×.
  Aqui, o token de brinquedo leva 2,8 ms em Julia puro e ~120 ms no Datadeps.
- A diferença: na placa quem pesa é a banda da ponte (80% do tempo é mover dados); no nosso decode, os dados
  que cruzam são pequenos (4 KB de ativação por token) e quem pesa é o caminho do comando (o custo por task).
- Um dígito vira 200 jobs pequenos, como um token vira ~200 kernels: é o argumento das tasks grossas (0.12).
- Experimento que sai daí: a "curva do slide 10" no Dagger, medindo tokens/s contra o número de kernels
  agrupados por task (1, 2, 4… 64), para escolher a granularidade da arquitetura A com número, não com chute.
- "Sem coerência de cache, o software decide o que vai para cada memória e move por DMA" (Occamy, Manticore)
  é a razão de existir runtime com In/Out/InOut: o CellSs (Bellens, Pérez, Badia, Labarta; SC'06), avô do
  OmpSs e do `depend` do OpenMP, nasceu para o Cell, que tinha scratchpad + DMA como o Snitch. Bom assunto
  para os aceleradores exóticos do Felipe. <https://www.ac.upc.edu/RR/2006/13.pdf>
- Ideias para a arquitetura que saem do desenho dele:
  - firmware residente + descritor de job + campainha = o executor persistente (C), e o descritor é o buffer de
    parâmetros que a B precisa (posição, tamanho do KV). A regra "a janela é de quem tem o job" é o protocolo
    de entrega entre o processo e o kernel persistente, sem lock;
  - a mesma campainha entre processos (escrita one-sided do descritor + sinal, como `put_signal` do NVSHMEM)
    tiraria as idas e voltas do worker no decode;
  - "roofline do runtime": no eixo x, trabalho por task; a rampa é o custo por task do Dagger. A rota 1 dele
    (menos bytes por conta) é a A/fusão (tasks maiores); a rota 2 (rampa mais alta) é a B/C e o RMA;
  - a decomposição multiplicativa do slide 12 (30× = 51 ÷ 10 × 5,75) como método para explicar os ~120 ms
    do token no Datadeps.
