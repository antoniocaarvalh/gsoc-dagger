# Inference Engine com o Dagger (decidido com o Julian, dezembro de 2026)

## O objetivo

Uma engine de inferência de LLM construída sobre o Dagger. **O objetivo principal é a portabilidade com
uma boa velocidade, não ser a engine mais rápida.** As metas, em ordem de prioridade:

1. **Portável:** rodar em NVIDIA, AMD, Intel e outros aceleradores (os "chips da Microsoft" entram aqui),
   e em combinações deles (várias GPUs, GPU + CPU, várias máquinas), sem reescrever o modelo para cada um.
2. **Boa velocidade:** na casa de ~50 tokens/s na geração (decode), ou seja, ~20 ms por token, num modelo
   pequeno ou médio quantizado e numa GPU decente.
3. **Usar o Dagger e melhorá-lo:** a engine é o caso de uso que puxa melhorias de métrica no Dagger em
   álgebra linear (matmul distribuído, attention, custo do runtime).

## A relação com o GSoC

O GSoC (escopo do Felipe: kernels de inferência no Dagger, backends MPI/NCCL/NVSHMEM e a comparação entre eles)
vai ser escrito como proposta, a parte "teórica". A engine é o trabalho prático que roda junto com ele: os
kernels do GSoC são as peças da engine, e a comparação de backends vira a camada de comunicação dela quando
o modelo não couber num acelerador só.

## O que já sabemos que pesa (dos trabalhos anteriores)

- **O custo do runtime é o maior risco para os 50 tokens/s.** Medido em outubro (`IDEIAS.md` seção 4): um
  token de brinquedo com 40 tasks levou 2,8 ms em Julia puro e ~120 ms no Datadeps; uma task num worker custa
  ~900 µs por 3 idas e voltas. Com um orçamento de ~20 ms por token, o Datadeps "estático" (gravar a região do
  token e repetir) deixa de ser uma frente paralela e vira pré-requisito.
- **O decode é limitado por banda de memória, não por conta.** O teto de tokens/s é aproximadamente a banda
  de memória do acelerador dividida pelos bytes lidos por token (pesos + KV cache). Isso decide qual modelo e
  qual quantização cabem na meta em cada hardware.
- **Portabilidade em Julia:** o Dagger já tem extensões para CUDA, ROCm, Intel (oneAPI), Metal e OpenCL, e o
  KernelAbstractions.jl permite escrever um kernel uma vez para vários backends. Falta conferir o que existe
  para os aceleradores da Microsoft.
- **A arena e o RMA continuam úteis:** endereços conhecidos antes e cópias one-sided são exatamente o que um
  decode repetitivo, token a token, aproveita.

## Plano de estudo até o início de janeiro

1. **Como uma inferência funciona, no nível intermediário:** prefill e decode, roofline, batching contínuo,
   gerência de memória do KV cache em páginas, kernels de attention, quantização, decodificação especulativa,
   paralelismo (tensor, pipeline, experts), prefix caching.
2. **vLLM:** arquitetura, escalonador, PagedAttention, CUDA graphs.
3. **SGLang:** RadixAttention, o runtime e o escalonador "sem overhead".
4. **As engines portáveis:** llama.cpp/ggml (CUDA, HIP, Vulkan, Metal, SYCL) e MLC-LLM, que são as mais
   próximas da meta de rodar em qualquer lugar.
5. **O desenho da engine no Dagger:** o que reaproveitar de cada uma e onde o Dagger entra.

**Mapa de estudo em imagem (13/12/2026):** `desenhos/estudo_inference_engine.png`. São 10 blocos na ordem do
cronograma do Felipe; cada um diz o que estudar, por que importa, onde ler e um "pronto quando" prático.
- **Até meados de janeiro:**
  1. como um LLM gera texto;
  2. roofline e por que o decode é limitado por memória;
  3. o formato do HF (config, safetensors, tokenizer);
  4. como as engines são feitas (llama.cpp, vLLM, SGLang).
- **Protótipo do fim de janeiro:**
  5. kernels portáveis em Julia;
  6. o Dagger para inferência;
  7. medir de verdade.
- **Fevereiro e março:**
  8. memória e serving;
  9. distribuição e comunicação (o GSoC);
  10. tirar o custo do runtime (arquitetura B).
- **Códigos pequenos para estudar:**
  - llama2.c (Karpathy): um Llama inteiro num arquivo C;
  - Jjama3.jl: Llama 3 em Julia;
  - nano-vllm (<https://github.com/GeeeekExplorer/nano-vllm>): um vLLM em ~1.200 linhas de Python, com
    prefix cache, TP e CUDA Graphs;
  - TileInfer.jl: um vLLM pequeno em Julia.

## Perguntas em aberto

- Os 50 tokens/s valem para qual modelo (tamanho, quantização) e qual hardware de referência?
- Batch 1 (um usuário) ou servir vários usuários ao mesmo tempo?
- Quais aceleradores da Microsoft exatamente, e existe caminho para eles a partir de Julia?

## Direção definida no Slack (13/12/2026, com o Julian e o Felipe)

- **A portabilidade de hardware o Dagger já resolve** (Julian): os processadores e scopes escolhem onde cada
  task roda, e o ecossistema GPU do Julia faz `mul!` e broadcast virarem a biblioteca de cada fabricante. O
  problema de verdade passa a ser **suportar modelos arbitrários, rápido e com eficiência**. Ressalvas nossas:
  os kernels eficientes (attention, GEMV quantizada, fusões) continuam sendo trabalho nosso, em KA para seguir
  portáveis; aceleradores exóticos não são processadores do Dagger hoje; Intel e Metal com Float16 precisam ser
  medidos.
- **Caminho escolhido: guiado por config** (Felipe), e não importar o grafo do modelo (ONNX/StableHLO via
  Reactant ficam de lado por enquanto). A experiência desejada: o usuário baixa o repositório do Hugging Face,
  chama uma rotina Julia apontando para ele, e o modelo roda sozinho, no nível de um `ollama run`. O Felipe
  aceita o custo: suportar todas as arquiteturas, com o multiple dispatch decidindo a execução.
- **Como tornar isso realista:** um registro de famílias com dispatch no `model_type` do `config.json` (llama,
  qwen2, mistral, gemma…) e blocos compartilhados (attention GQA, MLP SwiGLU/MoE, norms, variantes de RoPE),
  de modo que uma arquitetura nova seja um arquivo pequeno. O dispatch tem três camadas: a arquitetura (qual
  modelo), o kernel (qual array ou quantização) e o Dagger (qual processador).
- **Entra no protótipo por causa disso:** baixar do HF Hub, ler o `config.json`, ler safetensors e mapear os
  nomes dos pesos, e um tokenizador a partir do `tokenizer.json`. Antes de escrever do zero, conferir o que o
  Transformers.jl já faz (carregamento do HF e tokenizadores) para reaproveitar.
- **Contexto da conversa Julian e Felipe:** o Julian quer um protótipo, mesmo que só FP16, no começo de 2027,
  e vai usá-lo no dia a dia (roda Bonsai, Bekko e em breve Qwen4 no harness dele). As dores dele são ter que
  reservar VRAM para modelos locais e não conseguir dividir um modelo entre GPUs ou nós. O cronograma do
  Felipe: mapear os algoritmos até meados de janeiro; no fim de janeiro, álgebra linear em escala e um
  protótipo; em fevereiro, logs e análise de gargalos (comunicação, overhead, paralelização do DAG,
  escalonamento); em março, a proposta do GSoC atacando esses gargalos; de abril a agosto, a engine
  performática, robusta e portável; depois, pôster SRC e artigo até outubro. Metas de longo prazo: ser a
  primeira engine com suporte a aceleradores exóticos por padrão (Cerebras, SambaNova) e suporte a RLM
  (Recursive Language Models). Perguntar ao Julian o que é o "Bekko".
- **Estudo em andamento:** o livro *Inference Engineering* (Philip Kiely, 2026). Os capítulos já foram
  explicados; o Antonio ainda vai terminar a leitura.
- **Pesquisa de artigos (13/12/2026):** estão em `PESQUISA_INFERENCIA.md`:
  - ~100 trabalhos recentes e as ideias mais promissoras;
  - como os outros juntam portabilidade e velocidade, e o que o HPC traz;
  - um **mapa de decisões de arquitetura** (seção 16), para usar quando formos montar a engine;
  - as lacunas onde pode sair artigo.
