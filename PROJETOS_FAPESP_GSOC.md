# Os dois projetos: bolsa FAPESP e GSoC 2027

Combinado por e-mail com o Alfredo Goldman (orientador da bolsa, IME-USP) e o Felipe Tomé (mentor do GSoC)
entre 17 e 19/12/2026. Este arquivo junta a divisão, o plano da bolsa e o que ainda falta decidir. O
desenho técnico do primeiro protótipo está em `obsidian/Entendendo a estrutura/` (nota 05) e as escolhas
de arquitetura em `PESQUISA_INFERENCIA.md` (seção 16).

## A regra da divisão

Os dois projetos têm que se ajudar sem ser sobre o mesmo assunto.

- **FAPESP: conceitual.** Pensar, comparar e validar. O protótipo é de validação e não precisa virar
  contribuição para o ecossistema Julia (pedido do Alfredo).
- **GSoC: código.** Melhorias no próprio Dagger.jl (pedido do Alfredo: "vender o GSoC como as melhorias no
  código").
- **A sequência:** a análise feita na bolsa mostra o que otimizar no runtime, e isso vira o tema do GSoC
  (proposta do Felipe).
- **A base de estudo é a mesma** (inferência de LLM + Dagger), o que evita estudar duas áreas novas ao mesmo
  tempo.

## Bolsa FAPESP

- **Linha:** Iniciação Científica, bolsa concedida como item orçamentário do Projeto Temático do Alfredo
  (2019/26702-8, "Tendências em Computação de Alto Desempenho, do Gerenciamento de Recursos a Novas
  Arquiteturas de Computadores", vigência até 31/08/2027).
- **Início previsto:** 01/03/2027.
- **Título (PT):** Representação e escalonamento de inferência de LLMs como grafos de tarefas em sistemas
  heterogêneos de computação de alto desempenho.
- **Título (EN):** Representation and Scheduling of LLM Inference as Task Graphs on Heterogeneous
  High-Performance Computing Systems.
- **Classificação:** Ciência da Computação → Sistemas de Computação (especialidade: Arquitetura de Sistemas
  de Computação).
- **Palavras-chave:** computação de alto desempenho; inferência de modelos de linguagem (LLMs); grafos de
  tarefas; escalonamento de tarefas; computação heterogênea; runtimes de tarefas assíncronas.
- **Vínculo:** IME-USP, Departamento de Ciência da Computação.

### A ideia (nas palavras do Felipe, resumidas)

Representar o pipeline inteiro de inferência como um grafo de tarefas (DAG) e mostrar como isso abre portas
para análise de desempenho e para novos modelos de execução e de escalonamento. Se der certo, seria a
primeira inference engine portável em desempenho por estar implementada num runtime AMT (o Dagger).

### As três partes (pedido do Alfredo)

1. **Estado da arte:** quem faz coisas parecidas.
   - Engines: vLLM, SGLang, llama.cpp/ggml, MLC-LLM.
   - Grafos de tarefas para ML: FlexFlow, Alpa.
   - Runtimes de tarefas de HPC: Legion, StarPU, PaRSEC.
   - Escalonamento heterogêneo: Helix, prima.cpp.
   - Grafo gravado e repetido, fusão: Apophenia, Diffuse; "DAG dentro da GPU": MPK e os megakernels.
   - O levantamento já feito (~100 trabalhos) está em `PESQUISA_INFERENCIA.md`.
2. **Benefícios da solução:** portabilidade sem reescrever o modelo para cada fabricante; dividir o modelo
   em hardware heterogêneo com o escalonador decidindo pelo custo; análises de desempenho sobre o grafo
   (caminho crítico, custo por tarefa, roofline por estágio); o custo da interface entre o runtime e o
   acelerador, onde entra a área de co-design do Alfredo.
3. **Protótipo de validação:** uma engine mínima sobre o Dagger (Qwen3-0.6B, que não exige login como o
   Llama 3.2 1B; FP16, uma e depois duas GPUs, tarefas grossas), medida contra Julia puro e llama.cpp. O plano
   atualizado, com um "pronto quando" por passo, está no `INFERENCIA.md`; a nota 06 do Obsidian tem a versão anterior.

### As perguntas de pesquisa

1. **Granularidade:** em que nível cortar o grafo (kernel, camada, estágio, pedido)? Fino demais, o custo do
   runtime domina (2,8 ms em Julia puro contra ~120 ms no Datadeps num token de brinquedo); grosso demais,
   perde-se flexibilidade para escalonar.
2. **Estático × dinâmico:** o decode repete o mesmo grafo a cada token, mas o KV cache cresce; como gravar e
   repetir sem congelar o que muda?
3. **Escalonamento heterogêneo:** onde cada parte do grafo roda em hardware misturado, guiado por custo
   medido.
4. **Modelos de execução:** o mesmo grafo alimentando execução dinâmica, cronograma pronto antes da
   execução (os AOT schedulers do Julian) ou um executor persistente na GPU. As medições da seção 18 do
   `PESQUISA_INFERENCIA.md` mostram que tasks vivas entre os tokens custam mais de 10 vezes menos, mas tiram o
   grafo do escalonador; chegar perto desse custo sem esconder o grafo é o centro desta pergunta.
5. **Análise de desempenho:** o que o grafo permite medir e explicar (roofline, decomposição do tempo,
   métrica de portabilidade de desempenho de Pennycook).

### Cronograma (rascunho)

| Período | Bolsa | GSoC |
|---|---|---|
| jan–fev/2027 | (antes da bolsa) estudo e passos 1–3 do protótipo na CPU | — |
| mar–mai/2027 | estado da arte; protótipo na GPU; primeiras medições do custo do runtime | escolher o tema a partir das medições; submeter a proposta |
| jun–ago/2027 | escalonamento heterogêneo e análise de desempenho | as melhorias no código do Dagger |
| set/2027 → | relatório; pôster SRC e artigo | — |

## GSoC 2027

- **Mentor:** Felipe Tomé; mantenedor central: Julian Samaroo.
- **Natureza:** código no Dagger.jl.
- **Tema:** sai da análise da bolsa. Candidatos já medidos:
  - o custo de uma tarefa remota (~1 ms, com 3 idas e voltas de ~124 µs);
  - a ida e volta do `isopen(return_queue)` no laço do worker (`src/sch/Sch.jl`), um PR pequeno;
  - o Datadeps estático (gravar a região do token e repetir);
  - os backends de comunicação entre máquinas (MPI × NCCL × NVSHMEM), o escopo original do Felipe.

## O que ainda falta decidir

- **Duração da bolsa:** com início em 01/03/2027, 12 meses passariam do fim do Temático (31/08/2027).
  Perguntar ao Alfredo se fica limitada a 6 meses ou se o Temático será prorrogado.
- **Acumular a bolsa com o pagamento do GSoC:** seguir as regras da FAPESP e declarar o que for exigido.
- **O tema do GSoC** precisa estar claro em março, quando abre a submissão.
- **Fronteira dos kernels:** os de um dispositivo ficam na validação da bolsa; o matmul distribuído é
  comunicação (GSoC).

## Para depois (fora dos dois projetos)

- Compilação via MLIR para o Dagger rodar em aceleradores novos (o RISC-V/Snitch do Alfredo), numa segunda
  bolsa ou com um aluno do Alfredo. Já existe trabalho de MLIR para o Snitch (xDSL, Quidditch, snax-mlir),
  então o diferencial teria de ser a inferência de LLM e a ligação com um runtime de tarefas.
- Design de chip: bem mais para frente.
