# Contexto do projeto: GSoC 2027, Dagger.jl + Inferência de LLM

> Contexto trazido de conversas anteriores com o Antonio no claude.ai. Este ambiente é para **aplicar na prática**: código, experimentos, protótipos. Não é para estudo teórico. Responda sempre em **português**. Mensagens para os mentores vão em inglês simples, quando ele pedir.

---

## O que é o Dagger.jl

O Dagger.jl (https://github.com/JuliaParallel/Dagger.jl) é uma biblioteca em **Julia** para computação **paralela e distribuída**. Na prática, é um runtime do tipo **AMT (Asynchronous Many-Task)**.

- Você escreve tasks (`Dagger.@spawn f(x)` devolve um `DTask`) e declara **de quais dados cada uma depende**. Você não diz a ordem de execução nem onde cada task roda.
- O Dagger monta um **grafo dinâmico de dataflow** (um DAG) a partir dessas dependências.
- O **escalonador** decide onde e quando cada task executa: em qual thread, processo, nó ou GPU. Ele também cuida da movimentação de dados.
- **Datadeps** (`spawn_datadeps` com anotações `In`/`Out`/`InOut`) permite tasks que modificam dados no próprio lugar (in-place), com o Dagger resolvendo as dependências.
- Tem dois backends para rodar distribuído:
  - `Distributed` (o padrão do Julia);
  - **MPI**, no modelo SPMD (o mesmo programa rodando em todos os processos), lançado com `mpiexec`.
- Suporta GPUs por meio de extensões (CUDA, AMDGPU etc.).
- A diferença para o MPI puro: no MPI você programa toda a comunicação explicitamente. No Dagger você declara as dependências e o runtime coordena.
- Documentação: https://juliaparallel.org/Dagger.jl/dev/

## O projeto (Google Summer of Code 2027)

O objetivo geral é levar **inferência de LLM** para o Dagger.

O escopo foi definido pelo mentor Felipe e tem três partes:
1. Implementar no Dagger os **kernels principais** dos motores de inferência de LLM, como attention, KV cache e matmul distribuído. **Não** é para reimplementar um motor inteiro tipo vLLM.
2. Medir o **impacto de desempenho** de diferentes **backends de comunicação**: MPI, NCCL e NVSHMEM.
3. Produzir uma **comparação** entre esses backends com base nas medições.

### Ideias do Antonio

Estas ideias são hipóteses a validar, não fatos.

- **Disaggregated prefill/decode:** o fluxo em que o prefill gera o KV cache, ele é transferido e o decode consome é, no fundo, um grafo de dependência de dados. Isso encaixa naturalmente em Datadeps + MPI. É o ângulo mais promissor.
- **Speculative decoding em árvore:** a verificação dos ramos pode rodar em paralelo. A geração continua sequencial.
- **Trocar a coordenação artesanal do vLLM por um escalonador AMT genérico.** Aqui o ceticismo é obrigatório:
  - o vLLM é muito otimizado;
  - um runtime genérico adiciona overhead;
  - qualquer "melhora" precisa de métrica. **Medir, não assumir.**
- Linhas do `FEATURES_ROADMAP.md` do repositório onde ele pode contribuir: **"Datadeps → MPI Support"** e **"Datadeps → Memory Awareness"**. As duas são do Felipe.

## Pessoas

- **Felipe Tomé** (`@fda-tome`): mentor principal. Definiu o escopo do projeto e é o dono das linhas de Datadeps/MPI do roadmap.
- **Julian Samaroo** (`@jpsamaroo`): mentor e mantenedor central do Dagger. Cuida do lado GPU/distribuído.
- O Antonio fala com os dois pelo Slack. Há uma **reunião recorrente às segundas, por volta de 15h10 (horário de São Paulo)**.
- **Yan Guimarães:** fez o GSoC que integrou **MPI ao Dagger**, com os mesmos mentores. É uma boa referência para entender o backend MPI.

## Sobre o Antonio

- Estudante de Ciência de Dados na USP/ICMC (São Carlos).
- Forte em Python e matemática. Já trabalha com IA/LLM do lado de aplicação (LangChain, LangGraph, DSPy).
- **Julia e HPC são áreas novas para ele.**
- Ambiente já configurado: Julia via `juliaup` no Windows, VS Code, fork do Dagger.jl clonado com remotes configurados, primeiros exemplos rodados.
- Gosta de respostas diretas e honestas, inclusive "isso não vai funcionar" ou "precisa medir". Prefere ser criticado a ser validado.
- Ao explicar algo complexo, use diagramas.
- Mensagens para os mentores devem ter tom informal e não parecer escritas por IA.

## Primeira tarefa

**Explore o repositório do Dagger.jl antes de propor qualquer coisa.** Olhe:
- a estrutura de `src/`: scheduler, tasks, processors, scopes, chunks/memory spaces e Datadeps;
- a implementação do backend MPI;
- o suporte a GPU;
- o `FEATURES_ROADMAP.md`;
- os testes e exemplos.

Depois disso, proponha um primeiro experimento prático e pequeno. Por exemplo: um kernel de attention ou de matmul distribuído expresso como tasks do Dagger, com uma forma de medir o desempenho.
