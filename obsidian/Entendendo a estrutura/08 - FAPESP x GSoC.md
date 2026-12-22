---
tags: [fapesp, gsoc, planejamento]
---
# FAPESP × GSoC

> [!info] Estado (22/12/2026)
> Divisão aceita pelo Alfredo e refinada pelo Felipe por e-mail (18–19/12). Formulário da FAPESP em preenchimento. Detalhes em `PROJETOS_FAPESP_GSOC.md`, na raiz do repositório.

| | FAPESP (com o Alfredo, a partir de 1º/mar) | GSoC (com o Felipe, jun–ago) |
|---|---|---|
| **Natureza** | conceitual: pesquisa | código: melhorias no Dagger |
| **Foco** | representar o pipeline de inferência como grafo de tarefas (DAG) e escaloná-lo em hardware heterogêneo | otimizar no runtime o que a análise da FAPESP mostrar |
| **Partes** | estado da arte; benefícios da solução; protótipo de validação (não precisa virar contribuição para o Julia) | o tema sai da análise (candidatos: custo por task remota, `isopen` no laço do worker, Datadeps estático, backends de comunicação) |
| **Liga com** | representação e escalonamento (área do Felipe); análise de desempenho e co-design (área do Alfredo) | MPI / Datadeps (área do Felipe) |

- **Mesma base de estudo** (inferência + Dagger), **assuntos diferentes**: a FAPESP descobre, o GSoC conserta no código.
- A inovação, se der certo: a primeira inference engine portável em desempenho por estar num runtime AMT.

## Título da FAPESP
- **PT:** Representação e escalonamento de inferência de LLMs como grafos de tarefas em sistemas heterogêneos de computação de alto desempenho
- **EN:** Representation and Scheduling of LLM Inference as Task Graphs on Heterogeneous High-Performance Computing Systems

> [!warning] A conferir
> - A duração: o Temático vinculado vai até 31/08/2027; 12 meses a partir de 1º/mar passariam disso.
> - Regras da FAPESP sobre acumular com o pagamento do GSoC (declarar o que for exigido).
> - O tema do GSoC precisa estar claro já em março, quando abre a submissão.

## Depois
- Compilação MLIR para o Dagger rodar em aceleradores novos (RISC-V do Alfredo): segunda bolsa ou aluno do Alfredo.
- Design de chip: bem mais para frente.
