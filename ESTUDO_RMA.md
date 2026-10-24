# Estudo de MPI RMA (one-sided) para a frente do RMA/NVSHMEM

Plano de estudo montado em 21/10/2026. A base de MPI two-sided eu já tenho, então o foco é só o RMA, até
chegar no protótipo (`Rget` contra send/recv) e no desenho do RMA dentro do Datadeps.

Como cada aula funciona: o Claude explica o conceito (com diagramas), eu leio a seção indicada, rodo o
exercício no WSL em Julia/MPI.jl e depois revisamos juntos o que deu e o que surpreendeu.

## Ponto de partida (conferido no código em 21/10/2026)

- O `ext/MPIExt.jl` do Dagger (2.708 linhas) só usa two-sided (`MPI.Isend`/`MPI.isend`). Não há nada de RMA
  ainda.
- O MPI.jl tem em alto nível: `Win_create`, `Win_allocate_shared`, `Win_create_dynamic`, `Win_attach!`,
  `Win_detach!`, `Win_fence`, `Win_lock`, `Win_unlock`, `Win_flush`, `Win_sync`, `Get!`, `Put!`,
  `Accumulate!`, `Get_accumulate!`, `Fetch_and_op!` e `Get_address`.
- Só existem na camada crua (`MPI.API.*`): `MPI_Win_allocate`, `MPI_Win_lock_all`, `MPI_Win_unlock_all`,
  `MPI_Win_flush_all`, `MPI_Win_flush_local`, `MPI_Rget`, `MPI_Rput` e PSCW (`start`/`complete`/`post`/
  `wait`). Justamente o que o nosso desenho usa (`lock_all` + `Rget` + `flush`). Escrever esses wrappers pode
  virar um PR pequeno no MPI.jl.

## Referências

**Livro principal (recomendação do Felipe, 23/10/2026):** W. Gropp, T. Hoefler, R. Thakur, E. Lusk, *Using
Advanced MPI: Modern Features of the Message-Passing Interface*, MIT Press, 2014, no IEEE Xplore:
<https://ieeexplore.ieee.org/servlet/opac?bknumber=6981848>. A USP tem IEEE Xplore, mas não a coleção de
e-books da MIT Press; os capítulos em PDF ficam só na minha máquina (não vão para o repositório). Sumário
conferido em 23/10/2026: cap. 3 "Introduction to Remote Memory Operations", cap. 4 "Advanced Remote Memory
Access" e cap. 5 "Using Shared Memory with MPI" são os que interessam. O livro não fala de progresso
assíncrono; para isso ficam o Casper e o foMPI.

**Base das aulas (gratuitas):**

1. Curso "Intermediate MPI" da ENCCS: <https://enccs.github.io/intermediate-mpi/> (repositório:
   <https://github.com/ENCCS/intermediate-mpi>, licença CC BY 4.0). Três episódios de one-sided (conceitos,
   funções, sincronização) com exercícios em C em `content/code/day-3` e `content/code/day-4`. Janela
   dinâmica e `Rget` só aparecem citados.
2. T. Hoefler, J. Dinan, R. Thakur, B. Barrett, P. Balaji, W. Gropp, K. Underwood, "Remote Memory Access
   Programming in MPI-3", ACM Transactions on Parallel Computing, 2015.
   <https://www.unixer.de/publications/index.php?pub=201>. Escrito por quem desenhou o RMA do MPI-3: o porquê
   das decisões, modelo de memória e semântica.
3. V. Eijkhout, "MPI topic: One-sided communication", do livro gratuito *The Art of HPC*, vol. 2.
   <https://theartofhpc.com/pcse/mpi-onesided.html>.
4. Slides dos tutoriais de MPI avançado do SC (Balaji, Thakur, Hoefler, Gropp):
   <https://web.cels.anl.gov/~thakur/sc13-mpi-tutorial/> e os slides de RMA do Hoefler:
   <https://wiki.ncsa.illinois.edu/download/attachments/29164828/hoefler-mpi3rma-slides.pdf?api=v2>.

**Consulta:**

5. Padrão MPI 4.1, capítulo 13 "One-Sided Communications":
   <https://www.mpi-forum.org/docs/mpi-4.1/mpi41-report/node306.htm>.
6. `test/test_onesided.jl` do MPI.jl:
   <https://github.com/JuliaParallel/MPI.jl/blob/master/test/test_onesided.jl>.
7. Site dos autores do *Using Advanced MPI* (o livro principal, acima): <https://wgropp.cs.illinois.edu/usingmpiweb/>.

**Para ligar com o Dagger e o GSoC:**

8. M. Si, A. J. Peña, J. R. Hammond, P. Balaji, M. Takagi, Y. Ishikawa, "Casper: An Asynchronous Progress
   Model for MPI RMA on Many-Core Architectures", IPDPS 2015.
   <https://www.mcs.anl.gov/project/casper/contributor-docs/>. O problema do progresso.
9. R. Gerstenberger, M. Besta, T. Hoefler, "Enabling Highly-Scalable Remote Memory Access Programming with
   MPI-3 One Sided", SC13. <https://arxiv.org/abs/2001.07747>. Como se implementa RMA rápido por baixo.
10. H. Zhou et al., "DART-MPI: An MPI-based Implementation of a PGAS Runtime System", PGAS 2014.
    <https://arxiv.org/abs/1507.01773>. Um runtime PGAS inteiro em cima do RMA do MPI-3.
11. J. R. Hammond, S. Ghosh, B. M. Chapman, "Implementing OpenSHMEM using MPI-3 one-sided communication",
    OpenSHMEM 2014, <https://dx.doi.org/10.1007/978-3-319-05215-1_4> (código: OSHMPI,
    <https://github.com/jeffhammond/oshmpi>). A ponte SHMEM → RMA do MPI, e daí para o NVSHMEM.

**Extras:** exercícios de RMA da Uni Jena (<https://scalable.uni-jena.de/opt/pc/chapters/assignment_mpi_rma.html>)
e o MOOC gratuito de one-sided da HLRS (<https://www.hlrs.de/training/2021/MOOC2>).

## Aulas

"UAM" é o *Using Advanced MPI*; os números são as seções do livro.

| Aula | Tema | Leitura | Exercício (em Julia/MPI.jl) |
|---|---|---|---|
| 1 | O que é one-sided; origem e alvo; comunicação separada da sincronização | UAM 3.1 e 3.2; ENCCS "concepts"; Hoefler 2015, introdução | `rma-vs-nonblocking` |
| 2 | Janelas: create, allocate, shared, dinâmica + attach + `Get_address` | UAM 3.3 e 4.3; a janela dinâmica aparece em 4.8.4; ENCCS "Window creation"; padrão 13.2 | `rma-win-allocate` + versão com janela dinâmica |
| 3 | Operações: Put, Get, Accumulate, atômicos, `Rget`/`Rput` | UAM 3.4, 4.4 (`Fetch_and_op`) e 4.6 (Global Arrays; o `Rget` está em 4.6.4); ENCCS "RMA operations"; padrão 13.3 | `rma-put`, `rma-accumulate`, `Rget` via `MPI.API` |
| 4 | Sincronização ativa: fence e PSCW (para entender; não vamos usar) | UAM 3.5, 3.6 e 4.11 (épocas de exposição e de acesso); ENCCS "Active target" | `rma-fence`, `rma-pscw` |
| 5 | Sincronização passiva: lock, lock_all, flush | UAM 4.1, 4.2 e 4.8.1 a 4.8.3 (lista distribuída com `lock_all` + `flush`); ENCCS "Passive target"; Hoefler 2015 | `rma-lock-unlock`, π com lock + versão lock_all/`Rget` |
| 6 | Modelo de memória: unified/separate, `Win_sync`, acessos conflitantes | UAM 3.7, 4.7 (`Win_sync`), 4.9 e 4.10 (modelos de memória); Hoefler 2015; padrão 13.4 e 13.7 | padrão "escreve → sync → avisa → lê" |
| 7 | Progresso e desempenho: por que o `Get` trava | UAM 3.8 (o livro não trata de progresso); Casper; foMPI | dono ocupado contra dono parado |
| 8 | RMA dentro de runtimes | UAM 4.8 inteira (estrutura distribuída com janela dinâmica: a mais parecida com o Dagger) e cap. 5 (opcional); DART-MPI; OSHMPI | desenho do Dagger → RMA (slot/arena → janela, aliasing → endereço, dependência → quando ler) |

Depois da aula 8: o protótipo, `Rget` contra `Isend`/`Irecv` de 8 B a 64 MB, com o dono parado e ocupado.

## O que importa para o desenho no Dagger (guia para as aulas)

- **Janela dinâmica**, porque slots e arenas nascem durante a execução. O deslocamento vira o endereço
  absoluto, e o Dagger já o conhece: é o `RemotePtr` do `MemorySpan` no aliasing.
- **Alvo passivo**, porque o dono está ocupado rodando tasks. "Uma época por região" seria `lock_all` no
  começo e `unlock_all` no fim; a alternativa a medir é deixar a época aberta e usar só `flush`.
- **`Rget`**, para disparar várias leituras e esperar todas juntas.
- **Consistência:** a task escreve no dono com escrita local e o Dagger avisa o leitor por outro caminho. A
  regra provável é o dono fazer `Win_sync` depois da task e antes do aviso. A confirmar na aula 6.
- **Progresso:** sem RDMA (WSL, TCP, memória compartilhada), o `Rget` pode só andar quando o dono chama o
  MPI. Ver Casper, o progresso assíncrono do MPICH (`MPIR_CVAR_ASYNC_PROGRESS`) e as tasks de polling do MPI
  que a `jps/dev` já tem.
- **Tiles não contíguos:** datatype derivado (`MPI_Type_vector`/`subarray`) num `Rget` só, ou vários `Rget`.
  Medir os dois.
- **No WSL não há RDMA de verdade:** o protótipo valida a correção; o ganho real só aparece num cluster com
  InfiniBand ou GPUs NVIDIA.

## Anotações das aulas

(preencher conforme as aulas forem acontecendo)
