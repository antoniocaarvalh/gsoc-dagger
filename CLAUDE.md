# GSoC 2027: Dagger.jl + inferência de LLM (repositório de trabalho do Antonio)

Este repositório guarda os experimentos, as anotações e o contexto do meu trabalho no
[Dagger.jl](https://github.com/JuliaParallel/Dagger.jl). O **código** das mudanças fica no meu fork
(`https://github.com/antoniocaarvalh/Dagger.jl`), clonado ao lado desta pasta (veja "Montar o ambiente").

Leia primeiro: este arquivo, depois `IDEIAS.md` (histórico completo e números) e `PLANO_PRS.md` (os PRs em
detalhe). O contexto original do projeto está em `contexto/CLAUDE_do_Dagger.md`; copie esse arquivo para
`../Dagger.jl/CLAUDE.md` quando clonar o fork, porque ele não vai para o GitHub do Dagger.

## Como trabalhar comigo

- **Responda sempre em português.** Seja direto e honesto: prefiro ouvir "isso não vai funcionar" ou "precisa
  medir" a ser validado. Explique "meio técnico, meio leigo", com diagramas quando o assunto for complexo.
  Julia e HPC são áreas novas para mim; quando eu pedir, explique o que estamos fazendo para eu ir estudando.
- **Aulas só quando eu pedir.** Se eu pedir uma aula sobre algo que já foi explicado, avise que ela já foi
  dada e eu decido se quero mais. Quando eu mandar print de conversa, analise sem virar aula.
- **Mensagens para os mentores** (Julian e Felipe, pelo Slack) vão em inglês, sempre com a versão em português
  EXATAMENTE igual logo abaixo:
  - tom informal, de brainstorm e troca de ideias, sem soar como IA;
  - curtas, sem explicar o que eles já sabem;
  - nada arrogante: em caso de dúvida, tom de pergunta ("seria uma opção…?");
  - quando eu pedir, quebre em várias mensagens curtas.
- **PRs e commits:**
  - me mostre os textos (título, mensagem de commit e descrição) ANTES de postar;
  - escreva com frases longas e corridas, sem listas nem cabeçalhos;
  - **nenhuma menção a IA**, nunca linha `Co-Authored-By` de IA, commits no meu nome;
  - commit e push só quando eu pedir;
  - o estilo do repo é `Área: Verbo no imperativo…` no título, com parágrafos explicando motivo e números.
- **Testes:** rode os testes necessários antes de abrir PR. Nos testes do Dagger, rode também o modo `-p 0`
  (sem workers extras), que o CI usa. Avise antes de baterias longas (mais de ~1 h); prefiro só os arquivos
  relevantes a rodar a suíte inteira sem necessidade.
- **Pesquisa:** sempre procure artigos e outros runtimes (Legion/Realm, StarPU, PaRSEC, HPX, PGAS/SHMEM,
  MPI RMA) para melhorar as ideias e sair da caixinha; cite as fontes e registre no `IDEIAS.md`.
- **Arquitetura da engine:** antes de discutir ou decidir a arquitetura da Inference Engine, releia o
  `PESQUISA_INFERENCIA.md` (o mapa de decisões e as arquiteturas candidatas na seção 16, com os desenhos em
  `desenhos/`, as ideias na seção 0 e as lacunas na seção 17),
  compare as opções citando os artigos e proponha ideias novas. Artigos novos sobre a engine e o que for
  decidido entram nesse arquivo.
- **Chave do Jev:** fica na variável de ambiente `TYPESAFE_API_KEY`. Nunca leia, imprima ou grave a chave em
  arquivo nenhum.

## O projeto

- **Dagger.jl:** runtime AMT em Julia (tasks + grafo de dataflow + escalonador). O **Datadeps**
  (`spawn_datadeps` com `In`/`Out`/`InOut`) resolve dependências de tasks que mexem nos dados no lugar.
  Backends: Distributed.jl e MPI (SPMD, execução "uniforme").
- **GSoC 2027** (escopo do Felipe):
  1. kernels de inferência de LLM no Dagger (attention, KV cache, matmul distribuído);
  2. medir os backends de comunicação MPI, NCCL e NVSHMEM;
  3. comparar os backends.
- **Pessoas:**
  - **Felipe Tomé** (`@fda-tome`): mentor principal, área de MPI/Datadeps.
  - **Julian Samaroo** (`@jpsamaroo`): mantenedor central.
  - **Yan Guimarães:** fez o GSoC do MPI no Dagger.
  - Reunião às segundas, ~15h10 (São Paulo).

## Estado atual (19/10/2026)

**PRs abertos** (todos em `JuliaParallel/Dagger.jl`, com base `aot-schedulers-rebased`, a branch do PR #756
do Julian):

| PR | branch no fork | o que é |
|---|---|---|
| #776 | `datadeps-dagspec` | DAGSpec mais rápido: prefetch do aliasing em lote + barreiras de função. Matmul 75 → 4,7 ms por região. |
| #777 | `datadeps-direct-slots` | Slot criado com 1 viagem em vez de ~7. Lançamento do RoundRobin 30-40% mais rápido. |
| #782 (draft) | `datadeps-slot-arenas` | Arena por região (o "alocador AOT" do Julian). **Esta branch tem TUDO:** A + C + arena. |

- **Arena:** um bloco por worker antes do laço de lançamento, slots em base + deslocamento, liberação da
  arena inteira no fim da região (em segundo plano se der erro; o `wait_all` não mudou).
  - Matmul 4096/512, RoundRobin plano: região 3,3 → 1,97 s (lançamento 3 s → 0,17 s).
  - Cholesky 14-34% mais rápido nos 4 modos.
  - A suíte inteira passou.
- **Julian** vai fazer cherry-pick de tudo na `jps/dev` (para os benchmarks do SC) com o Codex. Avisei que o
  conflito da arena é de **design**: na `jps/dev`, com `sync=false` e o `slotcache.jl`, os slots vivem além da
  região, e a arena libera tudo no fim da região. A arena precisa ser amarrada ao contexto persistente do
  Datadeps lá.
- **O CI do GitHub fica vermelho por coisas da branch base**, não nossas:
  - os testes MILP de `test/datadeps/scheduling.jl` são instáveis;
  - o Julia 1.10 não carrega o Dagger (`lib/MetricsTracker` usa `Base.Lockable`);
  - nightly, macOS/LU e benchmarks são instáveis, segundo o próprio Julian.

## Frentes de trabalho

0. **Inference Engine com o Dagger (decidido com o Julian em dez/2026, a frente principal).** Engine de
   inferência de LLM sobre o Dagger, ~50 tokens/s e portável (NVIDIA, AMD, Intel e outros). Até o início de
   janeiro: estudar como funcionam vLLM, SGLang, llama.cpp e afins. O GSoC vira a proposta "teórica" e a
   engine, o trabalho prático. Detalhes e plano em `INFERENCIA.md`; artigos, ideias e o mapa de decisões de
   arquitetura em `PESQUISA_INFERENCIA.md`.
1. **RMA / NVSHMEM com o Felipe.** Transferências one-sided no Datadeps:
   - o desenho: janelas dinâmicas criadas na inicialização, uma época de acesso por região, `MPI_Rget`;
   - por que agora dá: as dependências do Datadeps dizem quando é seguro ler, os spans do aliasing dizem o
     que ler, e a alocação AOT/arena faz o endereço ser conhecido antes;
   - o Julian disse que isso destrava RDMA e é necessário para OpenSHMEM/NVSHMEM, e isso é a parte 2 do GSoC;
   - o quadro do Felipe: RPC e P2P já existem, faltam RDMA e as coletivas.

   Por onde começar:
   1. MPI no WSL;
   2. ler "Remote Memory Access Programming in MPI-3" (Hoefler et al., 2015) e como o `ext/MPIExt.jl` move
      dados;
   3. protótipo só com MPI.jl (janela dinâmica + `Rget` contra send/recv);
   4. trocar a movimentação de argumento entre ranks por `Rget` atrás de uma opção;
   5. pendurar a arena na janela.
2. **Datadeps "estático" para o decode** (ideia 3 do Julian): gravar a região e repetir.
   - Medido (`IDEIAS.md` seção 4): um token de 40 tasks leva 2,8 ms em Julia puro e ~120 ms no Datadeps.
   - Uma task vazia custa 55 µs no processo principal e ~900 µs num worker, por causa de 3 idas e voltas de
     ~124 µs.
   - Uma das idas e voltas é o `isopen(return_queue)` no laço do worker (`src/sch/Sch.jl`), um candidato a PR
     pequeno.
3. **Enzyme / Reactant** (destacadas pelo Felipe): conversar com o Yan para ver qual parte ele já faz.

## Bugs antigos do Dagger que encontrei (para virar issue)

- MemPool: o mesmo `DRef` duas vezes numa mensagem corrompe a serialização (`serialize_cycle_header`
  ignorado).
- Uma task que devolve o próprio argumento `InOut` faz o resultado apontar para um slot já liberado; ler
  depois da região derruba o worker.
- Logs com `timeline=true`: o `LogMove` (`src/sch/Sch.jl`) guarda o slot, e buscar os logs depois da região
  derruba o worker.
- A branch do AOT usa `Base.Lockable` (que só existe a partir do Julia 1.11), mas declara suporte ao 1.10.

## Montar o ambiente em outro computador

```bash
git clone https://github.com/antoniocaarvalh/gsoc-dagger experimentos-jev
git clone https://github.com/antoniocaarvalh/Dagger.jl Dagger.jl
cd Dagger.jl
git remote add upstream https://github.com/JuliaParallel/Dagger.jl
git fetch upstream
git switch datadeps-slot-arenas
cp ../experimentos-jev/contexto/CLAUDE_do_Dagger.md CLAUDE.md
cd ../experimentos-jev
julia setup.jl
```

- **Testes do Dagger** (dentro de `Dagger.jl`):
  - `julia --threads=2 test/runtests.jl --test datadeps`
  - e o modo do CI: `julia -t auto test/runtests.jl -p 0 --test datadeps`
- **Scripts** (dentro de `experimentos-jev`): `julia --project=. -t 2 <script>.jl`.
- **MPI** não roda direto no Windows: use WSL/Linux. **NVSHMEM** precisa de GPU NVIDIA.

## Pegadinhas

- **Fontes do Dagger em CRLF:** no Windows, `sed -i` do Git Bash troca para LF. Edite com ferramenta de
  edição ou Python com `\r\n`.
- **Processos julia:** mate só os que você iniciou (por PID), nunca todos.
- **Pipelines e monitores:** use `grep --line-buffered`, senão parece que travou.
- **Travamentos:** um `timedwait` dentro do script não dispara se o Dagger travar o processo; use um vigia
  externo.
- **Perfil no Windows:** o profiler amostra só a cada ~15 ms.
- **Comparações justas** (original x modificado): use ambientes gêmeos e alterne a ordem das rodadas (ABBA),
  porque a ordem pesa.

## Arquivos

- `IDEIAS.md`: histórico, decisões, números e pesquisa.
- `PLANO_PRS.md`: os PRs em detalhe.
- `INFERENCIA.md`: a Inference Engine com o Dagger (objetivo, metas, plano de estudo).
- `PESQUISA_INFERENCIA.md`: os artigos recentes que casam com a engine, as ideias novas, o mapa de decisões de
  arquitetura, as lacunas e, na seção 18, a avaliação da arquitetura com medições.
- `desenhos/`: os desenhos (PNG) das arquiteturas candidatas da engine e o mapa de estudo
  (`estudo_inference_engine.png`).
- `PROJETOS_FAPESP_GSOC.md`: a divisão entre a bolsa FAPESP (com o Alfredo Goldman, IME-USP, a partir de
  1º/03/2027: representação e escalonamento da inferência como grafo de tarefas) e o GSoC (melhorias no código do
  Dagger que saírem dessa análise), com o formulário e o que falta decidir.
- `obsidian/Entendendo a estrutura/`: notas de estudo (Obsidian) com o primeiro protótipo da engine passo a passo.
- `ESTUDO_RMA.md`: plano de estudo de MPI RMA (referências, aulas e o que importa para o Dagger).
- `prs/`: patches de cada PR (`antigos_com_B/` é a versão anterior, com a mudança no `wait_all`).
- `resultados/`: CSVs das medições.
- `avaliacao_engine/`: medições e testes de contrato da arquitetura proposta na seção 18 do `PESQUISA_INFERENCIA.md`
  (só CPU, modelos minúsculos). Precisam de um ambiente com Dagger e, no `contratos.jl`, também OpenCL, pocl_jll,
  Adapt e KernelAbstractions, que não estão no `Project.toml`; os `.py` rodam com `python3` puro.
- `contexto/`: o `CLAUDE.md` original do repositório do Dagger.
- **Scripts:**
  - `tempo_lancamento.jl`, `perfil_lancamento.jl`, `limite_greedy.jl`, `bench_dagspec.jl`: laço de lançamento
    e DAGSpec;
  - `decode_overhead.jl`, `decode_decomposicao.jl`, `custo_por_task.jl`, `conta_mensagens.jl`,
    `perfil_task_remota.jl`: custo do runtime no decode;
  - `jev.jl`, `jev_scheduler.jl`, `baseline.jl`, `tempo_decisao.jl`, `analise_decisoes.jl`: o experimento do
    escalonador com o Jev, cujas respostas ficam em `cache/respostas.jsonl`.

## graphify

This project has a knowledge graph at graphify-out/ with god nodes, community structure, and cross-file relationships.

Rules:
- When graphify-out/graph.json exists, run `graphify query "<question>"` before your first grep, search or source-file read for a codebase question, and put this rule in every subagent prompt that explores code. Read raw files only for lines the graph or an earlier read already located. Use `graphify path "<A>" "<B>"` for relationships and `graphify explain "<concept>"` for focused concepts. These return a scoped subgraph, usually much smaller than GRAPH_REPORT.md or raw grep output.
- If graphify-out/wiki/index.md exists, use it for broad navigation instead of raw source browsing.
- Read graphify-out/GRAPH_REPORT.md only for broad architecture review or when query/path/explain do not surface enough context.
- After modifying code, run `graphify update .` to keep the graph current (AST-only, no API cost).
- A committed graphify-out/graph.json is rewritten whole on every build, so a large diff to it in a pull request is expected. Do not flag it as churn or suggest skipping the graph rebuild or its hooks.
