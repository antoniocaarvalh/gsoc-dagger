# Pesquisa: artigos de inferência de LLM que casam com a engine no Dagger

Levantamento de 13/12/2026, para usar na hora de desenhar a engine (`INFERENCIA.md`) e a proposta do GSoC.
No mesmo dia ele foi ampliado com três seções: como juntar portabilidade e velocidade (seção 14), o que HPC e
programação paralela trazem (seção 15) e um **mapa de decisões de arquitetura** (seção 16), que é por onde
começar quando formos montar a engine. Os desenhos das arquiteturas candidatas estão em `desenhos/`, descritos
na seção 16.12. Em 22/12/2026 entrou a **avaliação da arquitetura** (seção 18), com medições, artigos novos e o
que mudaria no mapa da seção 16.
Conferências olhadas: OSDI, SOSP, NSDI, ASPLOS, EuroSys, FAST, MLSys, ISCA, MICRO, SC (e o workshop WACCPD),
ICLR, NeurIPS, ICML e IWOCL, mais o periódico ACM TACO, arXiv e blogs técnicos até dezembro de 2026.

**Como ler:**
- Cada entrada traz a referência, o que o trabalho faz, o número principal e **"Para nós"**, que diz onde ele
  encaixa na engine ou no Dagger. ★ = ler primeiro.
- Os números são dos próprios autores; quase nada foi reproduzido por terceiros. Quando a fonte foi só um
  resumo ou um blog, está dito.
- Os "clássicos" (seção 13) estão citados de memória, sem conferir de novo hoje.

---

## 0. As ideias com mais chance de virar algo novo

### 0.1 "Dagger dentro da GPU": um executor persistente (megakernel) portável, gerado do DAG do token

- **O que a literatura mostra:** no decode com batch 1, o custo está nas "bolhas" entre kernels, não nos
  kernels. Os megakernels, um kernel persistente que roda o forward inteiro com um escalonador de tasks dentro
  da GPU, ganham 1,2 a 1,7× de vLLM e SGLang (Hazy Research, MPK no OSDI'26, Cohere, SGLang/Meta). O MPK
  compila o modelo num grafo de tasks por SM e roda esse grafo com um runtime dentro do kernel, ou seja, é
  literalmente um "Dagger dentro da GPU".
- **A lacuna:** todos rodam só em NVIDIA (CUDA/PTX, H100/B200), e quase todos estão presos a um modelo.
  Ninguém tem um megakernel portável e gerado automaticamente para qualquer modelo. O HipKittens mostra que as
  abstrações de tile funcionam na AMD, mas com algoritmos diferentes.
- **Para nós:** o Datadeps "estático" grava a região do token (`IDEIAS.md` seção 4); o passo seguinte seria
  baixar esse grafo gravado para um executor persistente escrito em KernelAbstractions.
- **Risco:** o KA não garante progresso entre workgroups nem tem sincronização global, e os megakernels
  dependem disso. Na Apple e na ARM, nem a hipótese básica vale (Sorensen et al., OOPSLA'16 e '21; ver 16.12).
  Teria que medir em CUDA, ROCm, oneAPI e Metal. Um degrau intermediário é gravar e repetir
  com CUDA Graphs e HIP Graphs onde existirem, com o cuidado do PyGraph: um terço dos CUDA Graphs piora o
  desempenho quando usados sem critério.

### 0.2 Memória elástica entre modelos, dispositivos e nós (a dor do Julian de "reservar VRAM")

- **O que a literatura mostra:**
  - Prism/kvcached (OSDI'26): "ballooning" de memória da GPU entre vários modelos, com páginas físicas sob
    demanda; já roda em mais de 10.000 GPUs.
  - Aegaeon (SOSP'25): até 7 modelos por GPU, troca de modelo em menos de 1 s, 82% menos GPUs na Alibaba.
  - vAttention (ASPLOS'25): KV contíguo na memória virtual, com memória física sob demanda.
- **A lacuna:** quase todos dependem das APIs de memória virtual da CUDA (o wiki do kvcached já cita ROCm), e
  nenhum estende a memória para o host, para outra GPU ou para outro nó de forma portável.
- **Para nós:** MemPool + arena + tabela de blocos explícita (que é portável) dão memória elástica em qualquer
  fabricante, com transbordo para a CPU ou para outra máquina. É o cenário do Julian: Bonsai, Bekko e Qwen na
  mesma máquina, sem reservar nada de cara.

### 0.3 Colocação heterogênea automática (a dor do Julian de "não conseguir dividir entre GPUs ou nós")

- **O que a literatura mostra:**
  - Helix (ASPLOS'25): colocação de camadas em GPUs e redes heterogêneas como fluxo máximo + MILP, 3,3× de
    throughput.
  - prima.cpp (ICLR'26): modelos de 30 a 70B num cluster doméstico (notebooks, desktop, celular, Wi-Fi), com
    atribuição de camadas por algoritmo, 5 a 17× melhor que llama.cpp e exo.
  - "Revisiting Pipeline Parallelism" (OSDI'26): PP vence TP em GPUs sem NVLink quando o escalonamento é bom.
- **Para nós:** o Dagger já tem escalonador, e até MILP no Datadeps (`test/datadeps/scheduling.jl`). Uma
  engine que distribui camadas sozinha entre NVIDIA + Mac + CPU + outra máquina, guiada por custo medido, é
  um diferencial: o prima.cpp e o llama.cpp fazem isso só dentro do próprio formato e com regras fixas.

### 0.4 Um runtime só para o DAG do modelo e o DAG do programa (agentes e RLM)

- **O que a literatura mostra:**
  - Agentix (NSDI'26): escalonar programas, não chamadas, dá 4 a 15× de throughput.
  - Pie (SOSP'25): o programa do usuário controla o laço de geração e o KV, 1,3 a 3,4× em agentes.
  - KVFlow (NeurIPS'25): usa o grafo dos agentes para decidir o que despejar e o que pré-carregar do KV.
  - Ayo (ASPLOS'25): grafo de primitivas do app inteiro.
  - SuffixDecoding (NeurIPS'25): especulação sem modelo extra, até 5,3× em agentes.
  - RLM (MIT): chamadas recursivas, que formam um DAG dinâmico.
- **A lacuna:** todos são camadas em Python por cima do vLLM ou do SGLang, com o escalonador do programa
  separado do escalonador da GPU. Não achei nenhum sistema de serving feito para RLM.
- **Para nós:** no Dagger, uma chamada ao LLM e uma ferramenta são tasks do mesmo DAG, então o escalonador vê
  o programa inteiro (prioridade por programa, KV pré-carregado para o próximo passo, especulação por sufixo).
  É o "RLM out-of-the-box" do Felipe com base na literatura.

### 0.5 Comunicação: escolher o backend por mensagem (GSoC partes 2 e 3)

- **O que a literatura mostra:**
  - UMD (pôster no SC'25 + arXiv 2511.09557): em inferência multi-nó, o MPI vence o NCCL no all-reduce entre
    nós para mensagens de 256 KB a 1 MB, o NCCL vence dentro do nó, e um all-reduce NVSHMEM iniciado pela GPU
    (NVRAR) chega a 1,9× do NCCL no decode.
  - O NCCL 2.28 ganhou API de dispositivo, memória simétrica e GIN (RDMA iniciado pela GPU), copiando o modelo
    do NVSHMEM.
  - O DeepEP trocou o NVSHMEM pelo GIN do NCCL.
  - O MSCCL++ (ASPLOS'26) acelera o decode de vLLM e SGLang trocando o NCCL.
- **A lacuna:** ninguém compara MPI × NCCL (com GIN) × NVSHMEM × RCCL/rocSHMEM dentro de uma mesma engine,
  por padrão de comunicação do LLM (all-reduce do TP, all-to-all do MoE, send/recv do PP, transferência de
  KV), com escolha automática.
- **Para nós:** é o GSoC. O Dagger pode escolher o backend de comunicação por tamanho e topologia, como já
  escolhe o processador (um "dispatch de comunicação").

### 0.6 KV por RMA one-sided "puxado" (a frente com o Felipe)

- **O que a literatura mostra:**
  - KVDirect: o decode puxa o KV do prefill por RDMA (pull); o conector NIXL do vLLM também usa READ por
    padrão.
  - fabric-lib/TransferEngine (MLSys'26): WriteImm + um contador de conclusão que não depende da ordem,
    400 Gb/s em ConnectX-7 e AWS EFA.
- **Para nós:** o `MPI_Rget` do desenho do `IDEIAS.md` seção 5 é o "pull" deles, e o contador de conclusão é
  uma boa ideia para fechar a época de acesso sem barreira global.

### 0.7 Agendamento estático estilo Groq para o decode

- **O que a literatura mostra:** o SHIP (MLSys'26, Groq) pré-calcula o grafo de execução inteiro, inclusive a
  comunicação entre chips, e a execução é determinística.
- **Para nós:** os AOT schedulers do Julian (PR #756) + a arena (endereços conhecidos antes) + o Datadeps
  estático formam um "decode pré-agendado" num runtime genérico. É um bom argumento de que o caminho AOT do
  Julian é o certo para inferência.

### 0.8 Desempenho portável = kernel portável + autotuning

- **O que a literatura mostra:**
  - IBM: o backend Triton do vLLM foi de 19,7% para 100,7% do estado da arte depois de afinado e virou o padrão
    na AMD.
  - KernelTuner.jl (2026): a melhor configuração de um kernel KA é 3 a 7× mais rápida que a mediana em
    NVIDIA, AMD, Intel e Apple.
- **Para nós:** kernels KA com parâmetros (tamanho de bloco e de tile) afinados na primeira execução em cada
  máquina. Isso responde com dados à dúvida "portável é lento?".

### 0.9 Arquiteturas arbitrárias sem perder desempenho

- **O que a literatura mostra:**
  - O backend Transformers do vLLM roda qualquer modelo do HF pelo código de referência, e a documentação diz
    que o desempenho é igual ao da implementação nativa.
  - Jenga (SOSP'25): gerente de memória para modelos com camadas diferentes (sliding window, Mamba).
  - Marconi (MLSys'25): prefix caching para modelos híbridos.
- **Para nós:** isso valida o caminho "config + dispatch + blocos" do Felipe, e mostra que o gerente de
  memória precisa nascer genérico por tipo de camada.

### 0.10 Precisão elástica (ideia nova, precisa validar)

- **O que a literatura mostra:**
  - Any-Precision LLM (ICML'24): um modelo só guarda 3, 4, …, n bits ao mesmo tempo, no espaço de um modelo
    de n bits.
  - T-MAC e bitnet.cpp: GEMV de baixa precisão por tabela (LUT), portável e rápida em CPU.
- **A ideia:** quando a VRAM apertar, baixar a precisão do modelo em vez de descarregá-lo. Não achei ninguém
  que combine o "ballooning" com precisão variável. Precisa conferir a qualidade.

### 0.11 Datadeps estático automático, no estilo do Apophenia

- **O que a literatura mostra:**
  - O dynamic tracing do Legion (SC'18) memoriza a análise de dependências de trechos que se repetem.
  - O Apophenia (ASPLOS'25) acha esses trechos sozinho, com análise de strings sobre o fluxo de tasks, sem o
    programador marcar nada. Chega a 0,92–1,03× do traçado manual e acelera programas sem traço em 0,91 a
    2,82×.
  - **O tracing derruba o custo por task do Legion de ~1 ms para ~100 µs.**
- **Para nós:**
  - São os nossos números: ~1 ms por task remota no Dagger.
  - Em vez de pedir ao usuário "grave esta região", o Dagger perceberia que o trecho se repete e passaria a
    repetir o plano gravado.
  - O laço de decode é o caso perfeito: a mesma sequência a cada token.

### 0.12 Hierarquia de granularidade: o Dagger orquestra no grosso, a GPU executa no fino

- **O que a literatura mostra:**
  - Pelo Task Bench, ~100 µs é o menor tamanho de **tarefa** que os runtimes mais eficientes sustentam em
    escala, e um kernel de decode leva poucos µs.
  - Megakernels, SubGPU pipelining (NVIDIA, 2026) e Kitsune (TACO'25) organizam o trabalho fino dentro da
    própria GPU: estágios espaciais em grupos de SMs, ou filas em anel entre blocos.
- **Para nós:**
  - **Cada kernel não pode ser uma task do Dagger.** As tasks do Dagger devem ser estágios (grupos de camadas
    por dispositivo), requisições e chamadas de programa; dentro de cada task, os kernels rodam direto, ou
    gravados e fundidos.
  - Isso decide o MVP: um token vira poucas tasks grandes, e não ~200 tasks pequenas (uma por kernel).
  - O Diffuse (ASPLOS'25) já faz essa fusão de tasks e de kernels automaticamente no Legion (ver 16.12).

### 0.13 Avaliar com a métrica de portabilidade de desempenho do HPC

- **O que a literatura mostra:**
  - A métrica de Pennycook (2016) é a média harmônica das eficiências em cada plataforma, de aplicação ou de
    arquitetura.
  - Davis et al. (2024) mostram como usá-la e os limites dela; o Meganeura (2026) já a aplicou em ML.
  - Engines de LLM quase nunca reportam isso.
- **Para nós:** no artigo, mostrar a eficiência por plataforma (% da banda no decode, % do pico no prefill) e a
  métrica em NVIDIA, AMD, Intel e Apple. É uma contribuição de método, vinda do HPC, que a comunidade de LLM
  não usa.

### 0.14 Registro de kernels + seletor + autotuning, com multiple dispatch

- **O que a literatura mostra:**
  - O TokenSpeed (LightSeek, 2026) tem uma API de kernels portável, um registro central e um seletor que
    filtra e ranqueia os candidatos. Usa Triton como base, Gluon na AMD, CuteDSL na NVIDIA e bibliotecas do
    fabricante onde fizer sentido.
  - O vLLM tem 7 backends de attention só na ROCm.
  - O Helion faz autotuning antes da execução, testando milhares de configurações.
  - O AdaptiveCpp especializa o kernel no JIT com informação de execução ("adaptivity").
- **Para nós:**
  - O Julia já tem as três peças nativas: multiple dispatch (seleção pelo tipo), JIT (especialização por
    dispositivo e forma, como o AdaptiveCpp) e KernelTuner.jl (autotuning).
  - Um registro de kernels com dispatch, custo medido e um cache de afinação por máquina é o coração da camada
    de kernels.

---

## 1. Custo do runtime: lançamento, megakernels, gravar e repetir

- ★ **Hazy Research, "Look Ma, No Bubbles! Designing a Low-Latency Megakernel for Llama-1B"** (blog,
  maio/2025).
  - O forward inteiro do Llama-3.2-1B num kernel só: ~78% da banda da H100 e mais de 1,5× os sistemas
    existentes em batch 1.
  - Cada SM roda um interpretador de instruções em pipeline.
  - Em set/2025, o mesmo grupo fez um megakernel com TP para Llama-70B, voltado a throughput.
  - **Para nós:** é o cenário do Julian (1B, batch 1). Dá o teto a mirar e mostra que o custo está nas bolhas
    entre kernels. <https://hazyresearch.stanford.edu/blog/2025-05-27-no-bubbles>,
    <https://hazyresearch.stanford.edu/blog/2025-09-28-tp-llama-main>
- ★ **MPK, Mirage Persistent Kernel** (Cheng, Jia et al., OSDI'26; arXiv 2512.22219).
  - Compilador + runtime que transforma a inferência multi-GPU num megakernel: um grafo de tasks no nível de
    SM, executado por um runtime dentro do kernel.
  - Sobrepõe operadores, computação e comunicação; até 1,7× menos latência que SGLang e vLLM.
  - Código aberto; uma demo compila o Qwen3-8B.
  - **Para nós:** o desenho mais próximo de "DAG + escalonador dentro da GPU"; ler para o Datadeps estático.
    <https://arxiv.org/abs/2512.22219>, <https://www.usenix.org/conference/osdi26/presentation/cheng>
- **Cohere, "Inside the megakernel serving engine"** (blog, 08/09/2026).
  - O decode de um MoE de 30B (3,3B ativos) num kernel persistente, sincronizado por contadores na memória
    global.
  - 292 tok/s em batch 1 BF16 numa H100 (62% do limite físico); 1,58× o decode do vLLM e 1,25 a 1,41× fim a
    fim.
  - Limitações: só H100, só BF16, batch de 1 a 8, só decode, e preso ao modelo.
  - **Para nós:** mostra quanto custa não ser portável nem genérico. <https://cohere.com/blog/megakernels>
- **SGLang + Meta, "Muse Spark Open Ultrafast"** (LMSYS, nov/2026; visto só por fontes secundárias).
  - Um kernel por camada: os lançamentos por passo de decode caem de 1.450 para 97.
  - 1.109 tok/s em batch 1 com 8 GB300, com ~8.000 linhas de CUDA + PTX.
  - **Para nós:** até o SGLang está indo para megakernels; o lançamento é o gargalo reconhecido.
    <https://www.winzheng.com/en/review/muse-spark-megakernel-ultrafast>
- **AutoMegaKernel** (RightNow AI, arXiv 2606.09682, jun/2026).
  - Compila modelos Llama do HF num kernel cooperativo persistente.
  - Um validador estático do cronograma certifica ausência de deadlock e de condição de corrida (0 falsos
    aceites em 7.160 cronogramas adversariais).
  - Um agente melhora o kernel em 1,25 a 1,72× sobre a própria base, mas ele ainda perde para o cuBLAS em
    A100/H100.
  - **Para nós:** validar o cronograma estaticamente casa com o Datadeps, que já conhece as dependências.
    <https://arxiv.org/abs/2606.09682>
- **ForgeMegakernel** (arXiv 2609.12379).
  - Agentes geram megakernels por modelo, conferidos camada a camada por um oráculo.
  - 14 modelos de 0,6B a 13B, 50,5 a 85,9% de uso da banda, 1,21× sobre o SGLang afinado.
  - <https://arxiv.org/pdf/2609.12379>
- ★ **PyGraph** (Ghosh, Nayak, Panwar, Basu; arXiv 2503.19779, v3 dez/2025).
  - CUDA Graphs no PyTorch 2: de 400 grafos de 180 aplicações, **mais de um terço piora o desempenho**, por
    causa das cópias de parâmetros, entre outras coisas.
  - Com transformações e um perfilador de custo-benefício: 29% de média geométrica, até 3,36× (H100).
  - **Para nós:** gravar e repetir precisa de critério (decidir quando vale) e de evitar cópias de
    parâmetros, o que vale direto para o Datadeps estático. <https://arxiv.org/abs/2503.19779>
- ★ **"Eliminating Multi-GPU Performance Taxes"** (AMD, arXiv 2511.02168).
  - Três "impostos" do modelo bulk-synchronous: a sincronização em massa, a perda de localidade entre kernels
    e o lançamento.
  - A solução são kernels finos que fundem computação e comunicação (com o Iris).
  - **Para nós:** o "imposto bulk-synchronous" é o fim de região do Datadeps; é bom vocabulário para o artigo.
    <https://arxiv.org/abs/2511.02168>
- **NanoFlow** (OSDI'25).
  - Divide o batch em nano-batches dentro da GPU, para sobrepor computação, memória e rede.
  - 1,91× sobre vLLM, DeepSpeed e TensorRT-LLM (~68,5% do ótimo teórico).
  - Argumenta que servir com batch grande é limitado por computação.
  - **Para nós:** sobrepor dentro de um dispositivo é paralelismo de tasks numa GPU só.
    <https://www.usenix.org/conference/osdi25/presentation/zhu-kan>
- ★ **Task Bench** (Slaughter et al., SC'20) e **Posner et al.** (arXiv 2601.14608, jan/2026).
  - A métrica METG (Minimum Effective Task Granularity).
  - O achado: ~100 µs é a menor granularidade de tarefa que os sistemas mais eficientes sustentam em escala. É
    o tamanho da tarefa, e não o custo do runtime por task.
  - O Posner é do grupo que está comparando o Dagger com outros runtimes.
  - **Para nós:** medir o Dagger no decode com a METG (hoje, 55 µs no principal e ~900 µs num worker).
    <https://arxiv.org/abs/1908.05790>, <https://arxiv.org/abs/2601.14608>

## 2. Memória: KV cache, VRAM sob demanda e vários modelos

- ★ **vAttention** (Prabhu et al., Microsoft, ASPLOS'25).
  - KV contíguo na memória virtual, com memória física sob demanda (APIs de VMM da CUDA), e kernels de
    attention sem nenhuma mudança.
  - Decode até 1,97× mais rápido que o vLLM; prefill até 3,92× e 1,45× mais rápido que FlashAttention e
    FlashInfer paginados.
  - **Para nós:** alternativa à tabela de blocos, mas depende da VMM (o HIP tem algo parecido; Metal e oneAPI
    não). Para a portabilidade, a tabela explícita é mais segura, e a VMM vira um caminho rápido opcional.
    <https://arxiv.org/abs/2405.04437>
- ★ **Prism + kvcached** (OSDI'26; arXiv 2505.04021; Berkeley Sky + Rice + UCLA).
  - "Ballooning" de memória da GPU entre vários modelos, para pesos e KV: cada engine reserva um espaço
    virtual grande e as páginas físicas só são alocadas quando usadas; quando um modelo volta a ser usado, os
    outros encolhem.
  - Combina compartilhar espaço e compartilhar tempo; o kvcached roda em mais de 10.000 GPUs.
  - Um post fala em TTFT 1,2 a 28× melhor com vários LLMs, número não conferido no artigo.
  - **Para nós:** é a solução direta da reclamação do Julian.
    <https://www.usenix.org/conference/osdi26/presentation/yu-shan>, <https://github.com/ovg-project/kvcached>
- ★ **Aegaeon** (Alibaba + PKU, SOSP'25).
  - Auto-scaling de modelos decidido a cada token, até 7 modelos por GPU, troca de modelo em menos de 1 s.
  - Custo de auto-scaling 97% menor e throughput efetivo 1,5 a 9× maior.
  - Em produção: de 1.192 para 213 GPUs H20 (−82%). <https://ennanzhai.github.io/pub/sosp25-aegaeon.pdf>
- ★ **Jenga** (Zhang, Du, …, Stoica, Gonzalez; SOSP'25; arXiv 2503.18292).
  - Modelos com camadas heterogêneas (sliding window, Mamba, cross-attention) quebram a PagedAttention.
  - Alocador de dois níveis usando o MMC dos tamanhos de embedding, com APIs de cache por tipo de camada.
  - Até 79,6% mais uso da memória e até 4,92× de throughput (1,80× em média) sobre o vLLM.
  - **Para nós:** "modelos arbitrários" exigem um gerente de memória genérico por tipo de camada.
    <https://arxiv.org/abs/2503.18292>
- **Marconi** (MLSys'25, menção honrosa).
  - Prefix caching para modelos híbridos (Mamba): o estado recorrente não volta atrás, então só serve acerto
    exato.
  - Admissão e despejo pela chance de reuso: até 34,4× mais acertos e TTFT 71,1% menor.
  - <https://arxiv.org/abs/2411.19379>
- **Mooncake** (Moonshot/Kimi, FAST'25 best paper).
  - Arquitetura centrada no KV: separa prefill e decode e junta CPU, DRAM e SSD ociosos num pool de KV.
  - Transfer Engine com RDMA, NVMe-oF, TCP e CXL.
  - 115% e 107% mais requisições (A800 e H800); integrado ao SGLang e ao Dynamo.
  - <https://www.usenix.org/system/files/fast25-qin.pdf>
- **LMCache** (arXiv 2510.09665): camada de KV cache para empresas (reuso entre engines, offload).
  <https://arxiv.org/pdf/2510.09665>
- **OSDI'26, só títulos:** Strata (cache hierárquico de contexto longo) e ECHO (offload de KV com
  pré-carregamento, para attention esparsa). <https://www.usenix.org/node/318377>

## 3. Portabilidade de kernels

- ★ **HipKittens** (Hazy Research, MLSys'26 oral; arXiv 2511.08083).
  - Primitivas de tile em C++ para AMD (MI325X e MI355X).
  - As abstrações de tile funcionam na AMD, mas os algoritmos que as realizam (swizzle, uso de registradores)
    precisam ser repensados.
  - 1,2 a 2,4× sobre todas as alternativas em alguns casos; já foi para produção no AITER. Antes, os kernels
    AMD de pico eram escritos em assembly.
  - **Para nós:** "a interface é portável, a implementação não", o que confirma o desenho de dispatch + KA,
    com implementação própria por backend onde importar. <https://arxiv.org/abs/2511.08083>
- ★ **TileLang** (ICLR'26; arXiv 2504.17577).
  - Linguagem de tiles sobre o TVM, que separa o escalonamento do fluxo de dados.
  - Attention fundida em menos de 80 linhas de Python, mais rápida que Triton em H100 e AMD.
  - Backends CUDA, HIP e Metal. <https://arxiv.org/abs/2504.17577>
- ★ **IBM, backend Triton portável do vLLM** ("Portable high-performance LLM serving: a Triton backend for
  vLLM"; "The anatomy of a Triton attention backend").
  - O kernel de attention foi de 19,7% para 100,7% do estado da arte depois de afinado, e virou o padrão do
    vLLM nas AMD.
  - <https://research.ibm.com/publications/portable-highperformance-llm-serving-a-triton-backend-for-vllm>
- **FlashInfer** (MLSys'25 best paper; arXiv 2501.01005).
  - Um formato block-sparse que unifica os layouts de KV (paginado, radix…), templates de attention
    compilados JIT, e um escalonador balanceado compatível com CUDA Graphs.
  - Usado no SGLang, no vLLM e no MLC.
  - **Para nós:** um formato único de KV evita escrever um kernel por layout.
    <https://arxiv.org/abs/2501.01005>
- **Relax / MLC-LLM** (ASPLOS'25).
  - IR que junta grafo, laços e chamadas de biblioteca, com formas simbólicas.
  - Latência de decode 27% menor em NVIDIA; roda em celular e no navegador (WebGPU).
  - **Para nós:** o caminho "compilador" para portabilidade; é o contraponto no artigo.
    <https://arxiv.org/abs/2311.02103>
- **Triton-distributed** (ByteDance, arXiv 2504.19442) e **TileLink** (arXiv 2503.20313).
  - Comunicação dentro do Triton, compilada para NVSHMEM ou rocSHMEM, para sobrepor computação e
    comunicação. <https://arxiv.org/abs/2504.19442>
- **LLM-Inference-Bench** (arXiv 2411.00136).
  - Benchmark entre aceleradores: a AMD MI250 com vLLM ou llama.cpp chega perto da A100 em alguns casos.
  - O llama.cpp foi o mais lento, por não usar as otimizações de cada dispositivo.
  - <https://arxiv.org/pdf/2411.00136>

## 4. Julia: o que já existe

- ★ **cuTile.jl** (JuliaGPU + NVIDIA, 2026).
  - O modelo CUDA Tile no Julia, com o mesmo backend Tile IR do cuTile Python: kernels com broadcast e índice
    começando em 1.
  - Empata com o cuTile Python em soma de vetores e matmul; ainda imaturo em layernorm e FFT.
  - Exige Julia 1.11 e CUDA 13.1, e roda só em NVIDIA.
  - <https://developer.nvidia.com/blog/cutile-jl-brings-nvidia-cuda-tile-based-programming-to-julia>
- ★ **TileInfer.jl** (Antoine Buttier, Discourse, 10/11/2026).
  - "Um vLLM pequenininho" em Julia, para uma GPU, feito com cuTile.jl.
  - Documenta o KV cache, os kernels de attention e o speculative decoding; não está registrado.
  - **Para nós:** o protótipo em Julia mais parecido com o nosso; ler antes de começar. Ele é só NVIDIA e uma
    GPU, que é exatamente o que nós não queremos ser.
    <https://discourse.julialang.org/t/tileinfer-jl-a-tiny-vllm-built-to-play-with-cutile-jl/142856>
- ★ **KernelForge.jl + KernelIntrinsics.jl** (Pilliat, arXiv 2603.18695, mar/2026; palestra na JuliaCon
  2026).
  - O KA não expõe shuffle de warp, fences nem acesso vetorizado, então primitivas como scan, mapreduce e
    matvec acabam caindo para intrínsecos do fabricante.
  - O KernelIntrinsics oferece isso de forma portável (CUDA e ROCm; warp de 32 e 64).
  - **Para nós:** GEMV, softmax e RMSNorm precisam de redução por warp; usar esse pacote ou contribuir com
    ele. <https://arxiv.org/abs/2603.18695>
- ★ **KernelTuner.jl, "Portable to Efficient: Auto-Tuning Hardware-Agnostic GPU Kernels in Julia"** (arXiv
  2608.21227, ago/2026).
  - O primeiro autotuner do Julia, testado com kernels KA em NVIDIA, AMD, Intel e Apple.
  - A melhor configuração é 3 a 7× mais rápida que a mediana, e os kernels afinados superam os escritos à mão.
  - <https://arxiv.org/pdf/2608.21227>
- **Juliana** (UCM, 2025): traduz CUDA.jl para KA automaticamente; custo abaixo de 7% no Rodinia; rodou em
  NVIDIA, Intel, AMD e Apple.
  <https://docta.ucm.es/entities/publication/444f18ea-fdd3-46fd-950e-1bfa92d8d743/full>
- **Modelos em Julia:**
  - Jjama3.jl (MurrellGroup): Llama 3.1 e 3.2, com CUDA e Metal.
  - Transformers.jl: carrega modelos e tokenizadores do HF; há relatos antigos de lentidão e problemas com
    Float16.
  - Llama2.jl: GGUF na CPU.
  - <https://github.com/MurrellGroup/Jjama3.jl>
- **Reactant.jl** (EnzymeAD).
  - Compila Julia para MLIR/StableHLO/XLA (CPU, GPU, TPU), mas exige estilo funcional, sem mutação
    (limitação apontada pelo JLIR, arXiv 2609.04585).
  - **Para nós:** um caminho para TPU e outros aceleradores via XLA, mas que briga com o estilo in-place do
    Datadeps. <https://arxiv.org/pdf/2609.04585>

## 5. Heterogêneo, local e multi-dispositivo

- ★ **Helix** (CMU, ASPLOS'25).
  - Colocação do modelo em GPUs e redes heterogêneas como fluxo máximo, com MILP, e um pipeline próprio por
    requisição.
  - Clusters de 24 a 42 nós: até 3,3× de throughput, e latência 66% menor no prefill e 24% menor no decode.
  - <https://arxiv.org/abs/2406.01566>
- ★ **prima.cpp** (ICLR'26).
  - Um cluster doméstico (2 notebooks, um desktop e um celular, Wi-Fi de 320 a 610 Mb/s) com sistemas
    operacionais diferentes.
  - Pipeline em anel que sobrepõe disco e computação, e um algoritmo de atribuição de camadas (Halda).
  - 70B a 674 ms/token; 32B com especulação a 26 tok/s; TPOT 5 a 17× menor que llama.cpp, exo e dllama.
  - <https://arxiv.org/abs/2504.08791>
- ★ **"Revisiting Pipeline Parallelism for LLM Serving"** (Universidade da Coreia, OSDI'26).
  - Chunk adaptativo para as bolhas do prefill e delay scheduling para equilibrar o decode entre os estágios.
  - Qwen2.5 14B e 32B em 4 A100 40GB: o PP vence o TP. O PP precisa de menos banda, então serve para PCIe sem
    NVLink.
  - Código: FastPP. <https://www.usenix.org/conference/osdi26/presentation/hwang>
- **HeteroInfer** (Tsinghua + SenseTime, SOSP'25).
  - GPU + NPU no Snapdragon 8 Gen 3: a sincronização GPU-NPU custa ~400 µs, tanto quanto um kernel.
  - 1,34 a 6,02× sobre usar só a GPU ou só a NPU.
  - **Para nós:** sincronizar dispositivos é caro, a mesma lição do nosso ~900 µs por task remota.
    <https://arxiv.org/abs/2501.14794>
- **OpenTela** (OSDI'26, trilha de sistemas operacionais).
  - Unifica clusters HPC fragmentados para servir LLMs: 22 meses em uso, 13 milhões de requisições, 142
    modelos, mais de 1.000 pesquisadores.
  - **Para nós:** o lado HPC, que interessa ao Felipe.
    <https://www.usenix.org/conference/osdi26/presentation/yao>
- **EcoServe** (OSDI'26): desagregação parcial em clusters comuns (Ethernet), ~2 a 2,5× de goodput.
  <https://www.usenix.org/conference/osdi26/presentation/du>

## 6. Comunicação: MPI, NCCL, NVSHMEM (GSoC partes 2 e 3)

- ★ **"Understanding and Improving Communication Performance in Multi-node LLM Inference"** (UMD; pôster
  YALIS no SC'25; arXiv 2511.09557, v4 mai/2026).
  - Medido em Alps e Perlmutter: os paralelismos escalam mal por causa da comunicação.
  - **O MPI vence o NCCL entre nós para mensagens de 256 a 1.024 KB**, e o NCCL vence dentro do nó.
  - NVRAR, um all-reduce recursivo em NVSHMEM iniciado pela GPU: até 1,9× sobre o NCCL no TP multi-nó (Llama
    3.1 405B).
  - O blog do grupo nota que o MPI tem mais algoritmos, mas não combina com CUDA Graphs.
  - **Para nós:** o trabalho mais próximo do GSoC; ler inteiro. A nossa diferença é a engine portável e a
    escolha automática do backend. <https://arxiv.org/abs/2511.09557>,
    <https://pssg.cs.umd.edu/blog/2025/beyond-nccl/>
- ★ **"Demystifying NVSHMEM"** (arXiv 2606.05951, 2026).
  - Análise de sistema do NVSHMEM: memória simétrica, operações iniciadas pelo dispositivo, coletivas no
    dispositivo e GDA-KI/IBGDA (a GPU controla a placa de rede sem a CPU).
  - O NCCL adotou essas ideias depois. <https://arxiv.org/pdf/2606.05951>
- ★ **"GPU-Initiated Networking for NCCL"** (Hamidouche et al., NVIDIA; arXiv 2511.15076).
  - O NCCL 2.28 trouxe uma Device API com três modos: LSA (load/store por NVLink ou PCIe), Multimem (NVLink
    SHARP) e GIN (RDMA iniciado pela GPU, desde a 2.28.7). Tudo exige janelas de memória simétricas.
  - **Para nós:** o NCCL agora tem o seu "RMA", e precisa entrar na comparação com NVSHMEM e MPI RMA.
    <https://arxiv.org/abs/2511.15076>
- **De Sensi & Pichetti, "Exploring GPU-to-GPU Communication: Insights into Supercomputer Interconnects"**
  (SC'24; arXiv 2408.14090).
  - Até 4.096 GPUs em Alps, Leonardo e LUMI.
  - No LUMI, o RCCL ganha do MPI em até 4× com vetores grandes, mas o MPI leva até 10× menos tempo em
    coletivas pequenas. Em Alps e Leonardo, o NCCL ganha sempre.
  - **Para nós:** o vencedor depende da máquina, o que pede escolha automática.
    <https://arxiv.org/abs/2408.14090>
- **"The Landscape of GPU-Centric Communication"** (levantamento, arXiv 2409.09874).
  <https://arxiv.org/abs/2409.09874>
- ★ **MSCCL++** (Microsoft, ASPLOS'26; arXiv 2504.09014).
  - Primitivas + DSL + biblioteca de coletivas: 1,7× em coletivas (até 5,4×).
  - Decode 1,11× e 1,31× mais rápido que com NCCL no vLLM e no SGLang; adotado no RCCL (AMD) e no Azure.
  - <https://arxiv.org/abs/2504.09014>
- **Iris** (AMD, arXiv 2511.12500).
  - RMA multi-GPU escrito em Python/Triton, com um heap simétrico no estilo SHMEM, sem embrulhar o rocSHMEM ou
    o NVSHMEM.
  - Comunicação por tile dentro do próprio kernel. <https://arxiv.org/abs/2511.12500>
- **DeepEP** (DeepSeek) e **NCCL EP** (NVIDIA, arXiv 2603.13606).
  - O all-to-all do MoE com kernels de baixa latência sobre NVSHMEM/IBGDA; a V2 do DeepEP trocou o NVSHMEM
    pelo backend GIN do NCCL, e o NCCL EP reimplementa o mesmo dentro do NCCL.
  - **Para nós:** a indústria está convergindo para "NCCL com API de dispositivo".
    <https://github.com/deepseek-ai/DeepEP>, <https://arxiv.org/abs/2603.13606>
- **MegaScale-Infer** (ByteDance, arXiv 2504.02263).
  - Separa a attention e a FFN (MoE) em GPUs diferentes, com um pipeline pingue-pongue entre elas.
  - A comunicação M2N tem 4,2× o throughput do NCCL e latência 68,2% menor; 1,9× de decode por GPU.
  - <https://arxiv.org/abs/2504.02263>

## 7. Transferência de KV e RMA (a frente com o Felipe)

- ★ **KVDirect** (ByteDance + Rutgers, arXiv 2501.14743).
  - KV entre máquinas por RDMA no modo **pull** (o decode lê direto do prefill), com comunicação centrada em
    tensores e conexões dinâmicas.
  - O conector NIXL do vLLM também faz READ (pull) por padrão; a AWS propôs push para reduzir a serialização.
  - <https://arxiv.org/abs/2501.14743>
- ★ **fabric-lib / TransferEngine** (Perplexity, MLSys'26 oral; arXiv 2510.27656).
  - RDMA ponto a ponto portável entre placas de rede (ConnectX-7 e AWS EFA).
  - WriteImm + ImmCounter: a conclusão é detectada sem depender da ordem de chegada. 400 Gb/s.
  - Usado para KV desagregado, pesos de RL (1,3 s para um modelo de 1 trilhão de parâmetros) e MoE.
  - **Para nós:** o "contador de conclusão" é uma ideia para fechar épocas de RMA sem barreira.
    <https://arxiv.org/abs/2510.27656>
- **2026, só títulos:** ARK (colisões de rota na transferência de KV), SmartGen (transferência seletiva de
  KV), "An Internet for the KV Cache" (arXiv 2608.01526), Beluga (CXL para KV).

## 8. Escalonamento e serviço

- ★ **Llumnix** (Alibaba, OSDI'24).
  - Migração ao vivo de requisições entre instâncias, levando o KV junto: copia os blocos novos em rodadas, e
    o tempo parado fica perto de zero.
  - Usa a migração para balanceamento, desfragmentação e prioridades; até 36% de economia.
  - **Para nós:** o Dagger já move dados e tasks entre processadores; migrar uma requisição é mover a "task"
    de decode e o KV dela. <https://arxiv.org/abs/2406.03243>
- **ServerlessLLM** (OSDI'24) e **fastsafetensors** (IBM, IEEE CLOUD'25).
  - Carregar o checkpoint 3,6 a 8,2× mais rápido (formato próprio e pipeline em vários níveis), ou 4,8 a 7,5×
    mais rápido mantendo o safetensors (GPU Direct Storage e cópias paralelas).
  - **Para nós:** o "baixar do HF e rodar" do Felipe depende de carregar rápido; a partida a frio pesa também
    no uso local. <https://arxiv.org/abs/2401.14351>, <https://arxiv.org/abs/2505.23072>
- **OSDI'26, só título:** "Simple Is Better" (escalonamento de requisições). Os clássicos (Orca, Sarathi,
  DistServe, Splitwise) estão na seção 13.

## 9. Agentes, programas e RLM

- ★ **Recursive Language Models** (Zhang, Kraska, Khattab, MIT; arXiv 2512.24601, v2 jan/2026).
  - O prompt vira uma variável num REPL Python; o modelo escreve código que divide o prompt e se chama
    recursivamente nos pedaços. Há implementações abertas (`rlms`).
  - **Não achei nenhum sistema de serving feito para RLM: é uma lacuna.** <https://arxiv.org/abs/2512.24601>
- ★ **Autellix → Agentix** (Berkeley + DeepMind + SJTU, NSDI'26).
  - Escalona programas, não chamadas: o PLAS e o ATLAS priorizam pelo serviço que o programa já recebeu, sem
    precisar prever nada.
  - 4 a 15× de throughput na mesma latência que o vLLM, com um balanceador ciente de localidade.
  - <https://arxiv.org/abs/2502.13965>
- ★ **Pie** (Yale, SOSP'25).
  - Programas do usuário ("inferlets", em Wasm) controlam a geração e o KV.
  - 3 a 12% de custo extra em tarefas comuns e 1,3 a 3,4× de ganho em agentes.
  - <https://arxiv.org/abs/2510.24051>
- ★ **KVFlow** (UCSD + AWS, NeurIPS'25).
  - Um "Agent Step Graph": o KV é despejado conforme quantos passos faltam para o agente rodar, e
    pré-carregado da CPU para a GPU antes da hora.
  - Até 1,83× (um fluxo) e 2,19× (vários fluxos) sobre o SGLang com cache radix hierárquico.
  - Limitação: o grafo é fixo; um trabalho de 2026 (arXiv 2605.06472) ataca fluxos dinâmicos.
  - <https://arxiv.org/abs/2507.07400>
- **Ayo / Teola** (ASPLOS'25).
  - O app inteiro vira um grafo de primitivas, com paralelismo e pipeline entre módulos e um escalonador em
    dois níveis; até 2,09×. <https://arxiv.org/abs/2407.00326>
- **Symphony** (arXiv 2505.16502): o KV virtualizado como um sistema de arquivos, mais escalonamento de
  processos em dois níveis. <https://arxiv.org/abs/2505.16502>

## 10. Quantização e kernels de baixa precisão (Bonsai, 1-bit)

- ★ **T-MAC** (Microsoft, EuroSys'25).
  - GEMV de baixa precisão por tabela (LUT), sem desquantizar.
  - Kernel até 6,6× (3,6× em média) mais rápido que o llama.cpp na CPU, com 60 a 70% menos energia.
  - BitNet de 3B: 30 tok/s com 1 núcleo e 71 com 8 no M2 Ultra, e 11 tok/s num Raspberry Pi 5.
  - <https://arxiv.org/abs/2407.00088>
- ★ **bitnet.cpp** (arXiv 2502.11880) e **LUT Tensor Core** (ISCA'25).
  - Inferência sem perdas do BitNet b1.58 (pesos ternários), até 6,25× sobre precisão cheia; e um hardware
    feito para LUT.
  - **Para nós:** o Bonsai (1-bit) precisa exatamente desse tipo de kernel. A abordagem por LUT é portável,
    porque não depende de tensor cores. <https://arxiv.org/abs/2502.11880>
- **Marlin** (IST Austria, arXiv 2408.11743; não confirmei a conferência).
  - Kernel de pesos 4-bit × FP16 com ganho perto do ideal (~3,87×) até batch 16 a 32; 2,8× sobre o vLLM em
    batch 16. Só NVIDIA Ampere ou mais nova. <https://arxiv.org/abs/2408.11743>
- **Any-Precision LLM** (ICML'24) e **AnyBCQ** (arXiv 2510.10467).
  - Um modelo só guarda várias precisões ao mesmo tempo (planos de bits); o AnyBCQ corrige uma limitação do
    original. É a base da ideia de precisão elástica (0.10). <https://arxiv.org/abs/2402.10517>

## 11. Especulação e saída estruturada

- ★ **SuffixDecoding** (CMU + Snowflake, NeurIPS'25 spotlight).
  - Árvores de sufixo (uma global e uma por requisição), sem modelo de rascunho.
  - Até 5,3× em agentes (SWE-Bench, AgenticSQL); dá para combinar com o EAGLE-3.
  - **Para nós:** ideal para o harness do Julian, porque agentes repetem muito texto, e é barato de fazer em
    Julia, na CPU. <https://arxiv.org/abs/2411.04975>
- **EAGLE-3** (NeurIPS'25): até 6,5×, e 1,38× de throughput no SGLang com batch 64.
  <https://arxiv.org/abs/2503.01840>
- ★ **XGrammar** (MLSys'25).
  - Um autômato de pilha em bytes; o vocabulário é dividido entre tokens que não dependem do contexto (já
    pré-calculados) e tokens que dependem.
  - Até 100× menos latência por token e 80× fim a fim.
  - **Para nós:** o harness do Julian precisa de JSON e tool calls. <https://arxiv.org/abs/2411.15100>
- **Especulação distribuída (2026, só resumos):** DISCO (arXiv 2610.35957) e DiP-SD (arXiv 2604.20919;
  Qwen3-1.7B no dispositivo + Qwen3-32B na borda, até 17,89×).

## 12. Aceleradores exóticos

- ★ **WaferLLM** (Edinburgh + Microsoft, OSDI'25).
  - A primeira inferência em escala de wafer (Cerebras WSE-2), com MeshGEMM e MeshGEMV.
  - GEMV 606× mais rápida e 16× mais eficiente que numa A100; 10 a 20× sobre clusters de A100 com SGLang e
    vLLM. São ~7.000 linhas de CSL, com código aberto.
  - **Para nós:** se o Felipe conseguir a alocação na Cerebras, saiba que o modelo de programação é outro
    (uma malha de núcleos programada em CSL). O Dagger entra como orquestrador, não como gerador de kernel.
    <https://arxiv.org/abs/2502.04563>
- ★ **SHIP** (Groq, MLSys'26).
  - Inferência baseada em SRAM, com interconexão síncrona; o compilador agenda computação e rede de forma
    estática.
  - Centenas de bilhões de tokens por dia. Segundo fontes secundárias, a NVIDIA licenciou a tecnologia da
    Groq em dez/2025.
  - <https://mlsys.org/virtual/2026/oral/3834>
- **SambaNova SN40L** (MICRO'24).
  - Dataflow com três níveis de memória: 520 MiB de SRAM, 64 GiB de HBM e até 1,5 TiB de DDR.
  - Composition of Experts com 150 especialistas: 3,7 a 6,6× sobre DGX H100 e A100.
  - <https://arxiv.org/abs/2405.07518>
- **Levantamento "AI Hardware Accelerators for LLMs: Architectures and the Memory Wall"** (arXiv
  2608.28048, ago/2026).
  - Cobre GPU, TPU, Trainium, Groq, Cerebras, FPGA e processamento em memória.
  - A tese: "o sistema de memória virou o computador". <https://arxiv.org/pdf/2608.28048>

## 13. Runtimes de tasks e ML (o espaço do Dagger) e clássicos

- **FlexFlow / FlexFlow Serve / SpecInfer** (ASPLOS'24).
  - Um runtime de tasks assíncronas e não preemptivas para DNN, que serve LLMs com uma árvore de tokens:
    1,5 a 2,8× em modo distribuído e 2,6 a 3,5× com offload.
  - **Para nós:** o "runtime de tasks para LLM" mais próximo do Dagger na literatura.
    <https://arxiv.org/abs/2305.09781>
- **StarPU.**
  - StarONNX (relatório 2024 do time TOPAL, Inria): o ONNX Runtime dentro do StarPU, sem custo significativo.
  - Um trabalho de 2026 (Eyraud-Dubois, Grandsart e Swartvagher, WAMTA'26) **treina** o GPT-2 de 124M no
    StarPU, só em CPU, com uma task por camada. Por padrão o grafo não teve paralelismo, e ele só veio ao
    dividir os dados e as operações. Não é inferência, mas GPU, pipeline e CPU + GPU são os próximos passos
    deles, então vale acompanhar. Vi só os slides: <https://zenodo.org/records/18670719>
  - <https://radar.inria.fr/rapportsactivite/RA2024/topal/TOPAL-RA-2024.pdf>
- **Clássicos, de memória:**
  - PagedAttention/vLLM (SOSP'23).
  - Orca (OSDI'22, batching por iteração).
  - Sarathi-Serve (OSDI'24, chunked prefill).
  - DistServe (OSDI'24) e Splitwise (ISCA'24), a desagregação de prefill e decode.
  - LoongServe (SOSP'24).
  - SGLang (NeurIPS'24) e Parrot (OSDI'24).
  - FlexGen (ICML'23), PowerInfer (SOSP'24) e LLM in a Flash (ACL'24), sobre offload.
  - AWQ (MLSys'24) e QServe (MLSys'25), sobre quantização.
  - Medusa e Lookahead Decoding (ICML'24).
  - FlashAttention-3 (NeurIPS'24) e ThunderKittens (ICLR'25).
  - Pathways (MLSys'22).
- **Backend Transformers do vLLM** (blog e documentação, 2025–2026).
  - Roda qualquer modelo do HF pelo código de referência, e cai nele sozinho quando a arquitetura não tem
    implementação nativa. A documentação recente diz que o desempenho é igual ao da implementação nativa.
  - **Para nós:** prova que dá para ser genérico no modelo e otimizar no motor.
    <https://blog.vllm.ai/2025/04/11/transformers-backend.html>

## 14. Portabilidade com velocidade: como os outros juntam as duas coisas

Há quatro estratégias. As três primeiras buscam portabilidade, e a quarta é o caminho oposto.

### 14.1 Linguagem ou DSL de kernel portável + autotuning

- ★ **Mojo / MAX** (Modular).
  - Kernels em Mojo compilam para NVIDIA, AMD e Apple.
  - A Modular diz que o MAX empata com o vLLM na NVIDIA e passa dele na AMD (MI300X, MI325X, MI355X); são
    números do fabricante.
  - **Estudo independente** (Godoy et al., ORNL, workshop WACCPD do SC'25; arXiv 2509.21039): o Mojo empata
    com CUDA e HIP em kernels limitados por memória (stencil, BabelStream) na H100 e na MI300A, mas tem
    lacunas em atômicos na AMD e em kernels de computação com fast-math.
  - O site da Modular fala de uma compra pela Qualcomm, que não conferi.
  - **Para nós:** confirma a regra que já usamos: limitado por memória, o portável fica perto do nativo;
    limitado por computação, precisa do caminho do fabricante. <https://arxiv.org/abs/2509.21039>,
    <https://www.modular.com/blog/modular-25-6-unifying-the-latest-gpus-from-nvidia-amd-and-apple>
- ★ **Helion** (Meta, doado à Linux Foundation em mar/2026).
  - DSL em Python que compila para Triton, com autotuning feito antes da execução: milhares de configurações
    em ~10 minutos.
  - Uma definição de kernel para NVIDIA, AMD e Intel; o projeto recomenda levar para produção as
    configurações já afinadas. <https://pytorch.org/blog/helion/>
- **CubeCL** (Rust, a base do Burn).
  - Um kernel `#[cube]` vira CUDA, HIP, Metal, SPIR-V, WGSL ou SIMD de CPU.
  - Autotuning em tempo de execução, com cache, e os kernels leem os limites do hardware em vez de usar números
    fixos.
  - **Para nós:** é o análogo mais próximo do KernelAbstractions em outra linguagem, e já vem com autotuning;
    copiar a ideia do cache de afinação. <https://github.com/tracel-ai/cubecl>
- **AdaptiveCpp SSCP** (SYCL; IWOCL 2026).
  - Compila uma vez e faz JIT para PTX, amdgcn, SPIR-V, MSL e CPU; a "adaptivity" especializa o kernel com
    informação de execução.
  - SYCL e CUDA ficam dentro de 5% numa A100; no GROMACS em AMD, escolher o tamanho de workgroup no JIT deu
    até 35%.
  - **Para nós:** o Julia já faz JIT por dispositivo, então dá para especializar kernels por forma e por
    máquina do mesmo jeito. <https://www.iwocl.org/wp-content/uploads/IWOCL-2026-Alpay-AdaptiveCpp.pdf>
- **FlagGems / FlagTree** (FlagOS, BAAI).
  - Biblioteca de 180 a 200+ operadores em Triton, registrada no ATen do PyTorch; o compilador FlagTree cobre
    chips de 12 fabricantes.
  - **Para nós:** o exemplo mais radical de "um código de operador, muitos chips", inclusive aceleradores fora
    de NVIDIA e AMD.
    <https://pytorch.org/blog/flaggems-joins-the-pytorch-ecosystem-triton-powered-operator-library-for-universal-ai-acceleration/>
- **SYCL em aplicações limitadas por banda** (arXiv 2309.10075): portabilidade muito boa entre Intel, AMD e
  NVIDIA, competitiva com as versões nativas. Um trabalho do ORNL, visto só por resumo, relata DNN em SYCL ~50%
  mais lenta sem otimizar e a 90% do cuDNN depois de otimizada.
- Já citados nas seções anteriores: TileLang, o backend Triton da IBM, KernelTuner.jl e HipKittens.

### 14.2 API de kernels portável + kernels plugáveis por fabricante

- ★ **TokenSpeed** (LightSeek, 2026).
  - A API pública de operadores é a mesma em toda plataforma; um registro central e um seletor descartam os
    kernels incompatíveis e ranqueiam os candidatos.
  - Começa pelo Triton (base funcional e referência numérica) e otimiza com Gluon (AMD), CuteDSL (NVIDIA) e
    bibliotecas do fabricante.
  - Kimi K3 em 8 MI355X: 216 tok/s por usuário com concorrência 1, 1,4× o ATOM (números próprios).
  - **Para nós:** é o desenho que o multiple dispatch do Julia faz naturalmente.
    <https://pytorch.org/blog/lightseek-tokenspeed-kernel/>
- **vLLM:** 7 backends de attention na ROCm, plugins de hardware (Ascend, TPU, Gaudi…) e o backend
  Transformers como rede de segurança para modelos sem implementação nativa.
  <https://vllm.ai/blog/2026-02-27-rocm-attention-backend>
- **llama.cpp / ggml:** backends CPU, CUDA, HIP, Metal, Vulkan, SYCL e outros, mais o `ggml_backend_sched`,
  que atribui cada nó do grafo a um backend que suporte a operação, com a CPU como último recurso.

### 14.3 Compilar o grafo para APIs abertas (Vulkan, Metal, WebGPU)

- ★ **WebLLM** (arXiv 2412.15803).
  - O MLC-LLM e o TVM geram kernels WebGPU, e o resultado chega a 80% do desempenho nativo no mesmo aparelho.
  - Um trabalho de 2026 (arXiv 2610.39761), com especulação residente na GPU, decodifica 3,5 a 8,6× mais
    rápido que o WebLLM no navegador. <https://arxiv.org/abs/2412.15803>
- ★ **Meganeura** (Malyshau, arXiv 2608.01563, ago/2026).
  - Um compilador nativo compacto (grafo tipado, autodiff, planejador de memória) para Vulkan e Metal, sem
    CUDA, ROCm nem Python.
  - Numa GPU AMD, 4 de 5 cargas de inferência ficam a até 1,10× do PyTorch ROCm compilado. Usa a métrica de
    Pennycook. O autor não é neutro. <https://arxiv.org/abs/2608.01563>
- **llama.cpp com Vulkan.**
  - Na NVIDIA, com cooperative matrix 2, fica perto do CUDA no decode, às vezes acima (apresentação da NVIDIA
    no Vulkanised 2026); no prefill ainda fica atrás.
  - Na AMD, fica atrás do ROCm, principalmente no prefill.
  - **Para nós:** as APIs gráficas servem para o decode (memória) e perdem no prefill (computação); de novo a
    mesma regra. <https://forums.developer.nvidia.com/t/vulkan-as-alternative-backend-for-llama-cpp/363516>
- **ExecuTorch** (PyTorch; arXiv 2605.08195).
  - Compilação antes da execução para um arquivo `.pte`; "partitioners" entregam subgrafos aos backends
    (XNNPACK, CoreML, QNN, Vulkan, OpenVINO…), com a CPU como último recurso.
  - <https://arxiv.org/abs/2605.08195>
- **tinygrad:** caminho próprio, até com driver em espaço de usuário na AMD; a evidência mais forte é de treino,
  não de inferência.

### 14.4 O caminho oposto: engines nativas de uma plataforma (Apple)

- **Estudo comparativo** (arXiv 2511.05502, M2 Ultra): o MLX tem o maior throughput sustentado, o MLC-LLM o
  menor TTFT, e o llama.cpp é eficiente para um fluxo só.
- **BaseRT** (arXiv 2607.00501): argumenta que o MLX perde desempenho com a avaliação preguiçosa e o
  escalonamento de framework, e propõe um runtime Metal nativo.
- **SiliconBench** (arXiv 2609.19169): mede memória e concorrência em máquinas de memória unificada.
- **Para nós:** no Mac, o alvo a bater é o MLX no decode e o MLC-LLM no TTFT. A lição do BaseRT para o Dagger
  é que o overhead de framework pesa. <https://arxiv.org/abs/2511.05502>, <https://arxiv.org/abs/2607.00501>

### 14.5 Lições da seção

1. **Limitado por memória (decode):** o kernel portável chega perto do nativo (estudo do Mojo no ORNL, SYCL em
   aplicações de banda, Meganeura, Vulkan no decode).
2. **Limitado por computação (prefill):** precisa do caminho do fabricante ou de muito trabalho por
   arquitetura (fast-math no Mojo, SYCL de 50% para 90% do cuDNN só depois de otimizar, HipKittens).
3. **O autotuning fecha boa parte da diferença:** o Triton da IBM foi de 19,7% para 100,7%; KernelTuner.jl
   dá 3 a 7×; Helion, CubeCL e AdaptiveCpp vão na mesma linha.
4. **O desenho que vence em produção:** API portável + kernels plugáveis + registro e seletor + uma versão
   genérica como último recurso (TokenSpeed, vLLM, ggml).
5. **Ninguém junta isso a um runtime distribuído genérico:** todos rodam num nó ou dependem de NCCL ou Ray por
   fora. É o espaço do Dagger.

## 15. O que HPC e programação paralela trazem para a inferência

| Técnica do HPC | Onde aparece em LLM | Evidência | Para nós |
|---|---|---|---|
| **Memorizar e repetir grafos de tasks** (dynamic tracing do Legion, SC'18; Apophenia, ASPLOS'25) | CUDA Graphs, megakernels | No Legion, o tracing leva o custo por task de ~1 ms para ~100 µs; o Apophenia acelera 0,91 a 2,82× sem anotação | Datadeps estático automático (0.11). <https://arxiv.org/abs/2406.18111> |
| **Sobredecomposição** (Charm++, HPX: mais pedaços que processadores) | nano-batches (NanoFlow), SubGPU pipelining (NVIDIA, arXiv 2611.14904), Kitsune (TACO'25, arXiv 2502.18403) | NanoFlow 1,91×; SubGPU: banda de 71,8% para 83,6% do pico e iteração 10% mais curta; Kitsune 1,3 a 2,3× em inferência | Estágios espaciais dentro do dispositivo (0.12) |
| **Modelos de desempenho + escalonamento heterogêneo** (StarPU com modelos históricos, estilo HEFT; citado de memória) | Helix (MILP), prima.cpp (Halda) | Helix 3,3×; prima.cpp 5 a 17× | Escalonador do Dagger com custo medido por kernel e dispositivo (0.3) |
| **Roofline** (Williams, Waterman, Patterson, CACM 2009) | LLM-Viewer (arXiv 2402.16363), RooflineBench (arXiv 2602.11506) | O decode é limitado por memória; medir o pico real, não o da ficha técnica | Metas em % da banda; explicar para onde vai o tempo |
| **Métrica de portabilidade de desempenho** (Pennycook, Sewall, Lee 2016, arXiv 1611.07409; Davis et al., arXiv 2402.08950) | Quase ausente em LLM (o Meganeura usa) | — | Método de avaliação do artigo (0.13) |
| **Autotuning** (tradição do ATLAS e do FFTW; Kernel Tuner) | Helion, KernelTuner.jl, CubeCL | 3 a 7× sobre a configuração mediana | Cache de afinação por máquina (0.14) |
| **PGAS e comunicação one-sided** (OpenSHMEM, MPI RMA) | NVSHMEM, GIN do NCCL, Iris, fabric-lib, KVDirect | All-reduce NVRAR 1,9× mais rápido que o NCCL | Frente de RMA (0.6) |
| **Sobrepor comunicação e computação** (MPI não bloqueante) | Flux, TileLink, Triton-distributed, MPK, "Three Taxes" | MPK até 1,7× | Tasks de comunicação no mesmo DAG das de computação |
| **Coletivas hierárquicas e cientes de topologia** (MPICH e Open MPI afinados) | NCCL, MSCCL++, NVRAR recursivo | MSCCL++ acelera o decode 1,1 a 1,3× | Escolher o backend por tamanho e topologia (0.5) |
| **Algoritmos que evitam comunicação** (Cannon, matmul 2.5D; Tesseract no treino) | SPD (arXiv 2502.20727): corta a sincronização da attention, −20% de latência com <1% de perda; comunicação de TP em baixa precisão (arXiv 2411.07942) | — | **Lacuna:** não achei nada desse tipo para o decode |
| **Migração e balanceamento de carga** (Charm++) | Llumnix | até 36% de economia | Migrar requisição e KV entre processadores |
| **Álgebra linear densa por tasks** (PLASMA/DPLASMA, Chameleon/StarPU, SLATE; o matmul e o Cholesky do Datadeps) | Prefill com lote grande, TP | — | É onde entra o "linalg em escala" do Felipe |
| **Benchmark de runtimes** (Task Bench, METG) | — | METG de ~100 µs em escala | Medir o Dagger no decode |

## 16. Mapa de decisões de arquitetura (usar quando formos montar)

Para cada decisão: as opções, a evidência, a recomendação atual (do MVP para depois) e o que medir para
decidir de verdade. É um ponto de partida para discutir, não uma decisão tomada.

### 16.1 Como descrever o modelo

- **Opções:**
  - (a) `config.json` + dispatch no `model_type` + blocos, o caminho do Felipe;
  - (b) importar o grafo (ONNX, ou StableHLO via Reactant);
  - (c) chamar o código de referência, como o backend Transformers do vLLM.
- **Evidência:**
  - O backend Transformers do vLLM diz ter desempenho igual ao nativo.
  - Jenga e Marconi mostram que camadas heterogêneas pedem um gerente de memória genérico.
  - O Reactant exige estilo funcional, sem mutação.
- **Recomendação:** (a) no MVP, com (b) como rota de fuga para arquiteturas exóticas.
- **Medir:** linhas de código e tempo para adicionar uma arquitetura nova.

### 16.2 Camada de kernels

- **Opções:** KA genérico; bibliotecas do fabricante; cuTile.jl (só NVIDIA); KernelIntrinsics (operações de
  warp); compilador (Reactant/MLIR).
- **Evidência:** seções 3, 4 e 14.
- **Recomendação:** um registro de kernels por multiple dispatch:
  - decode em KA, com KernelIntrinsics para as reduções e com autotuning;
  - GEMM do prefill nas bibliotecas do fabricante;
  - cuTile e kernels do fabricante como caminho rápido opcional.
- **Medir:** % da banda no decode e % do pico no prefill em cada dispositivo, e a métrica de Pennycook entre
  eles.

### 16.3 Modelo de execução e granularidade

- **Opções:**
  - (a) tasks dinâmicas finas;
  - (b) tasks grossas (um estágio ou um token), com os kernels chamados direto dentro;
  - (c) região gravada e repetida (Datadeps estático, CUDA/HIP Graphs, estilo Apophenia);
  - (d) executor persistente (megakernel);
  - (e) agenda pronta antes da execução (Groq, AOT do Julian).
- **Evidência:** Task Bench (METG de ~100 µs), as nossas medidas (~1 ms por task remota), PyGraph, Apophenia,
  MPK, Hazy, SHIP.
- **Recomendação:** (b) no MVP, medido contra tasks vivas entre os tokens, que são o piso de custo (seção 18.1);
  (c) em fevereiro, que é a pesquisa do Datadeps estático; (d) e (e) como pesquisa e artigo.
- **Medir:** ms por token comparado ao Julia puro, a METG e o número de lançamentos por token.

### 16.4 Memória e KV

- **Opções:** contíguo; tabela de blocos (paginado); VMM (vAttention, kvcached); ballooning entre modelos
  (Prism); hierarquia CPU/SSD (Mooncake, LMCache); alocador por tipo de camada (Jenga).
- **Recomendação, em ordem:**
  1. contíguo, atrás de uma interface (MVP);
  2. tabela de blocos portável + MemPool/arena;
  3. ballooning entre modelos (a dor do Julian);
  4. transbordo para a CPU ou para outro nó.
- **Medir:** memória reservada × memória usada, e o TTFT ao trocar de modelo.

### 16.5 Divisão entre dispositivos

- **Opções:** um dispositivo; PP; TP; EP (MoE); colocação automática heterogênea.
- **Evidência:** Revisiting PP (OSDI'26), prima.cpp, Helix, UMD.
- **Recomendação, em ordem:**
  1. uma GPU (MVP);
  2. PP, que combina com o Dagger e com máquinas sem NVLink, inclusive um Mac junto com uma NVIDIA;
  3. TP dentro de um nó com NVLink;
  4. colocação automática com o escalonador e o MILP do Dagger.
- **Medir:** tok/s conforme o número de dispositivos, e as bolhas do pipeline.

### 16.6 Comunicação

- **Opções:** Distributed.jl; MPI (two-sided e RMA); NCCL (com a API de dispositivo e o GIN); NVSHMEM;
  RCCL/rocSHMEM; MSCCL++.
- **Recomendação:** começar com o que o Dagger já tem e criar um "dispatch de comunicação" por padrão
  (all-reduce, all-to-all, send/recv, KV) e por tamanho de mensagem. O GSoC mede e decide.
- **Medir:** latência e banda por tamanho de mensagem e por padrão, dentro do nó e entre nós.

### 16.7 Escalonamento de requisições

- **Opções:** batch 1; continuous batching; chunked prefill; prefix caching (radix); escalonamento por
  programa (Agentix); pré-carregamento guiado pelo grafo (KVFlow).
- **Recomendação:** batch 1 no MVP (o uso do Julian), depois continuous batching com prefix caching, depois
  escalonamento por programa (agentes, RLM).

### 16.8 Formatos numéricos

FP16/BF16 no MVP (o pedido do Julian), depois INT8/INT4 por blocos (estilo GGUF), depois 1-bit e ternário por
LUT (Bonsai; T-MAC, bitnet.cpp), FP8/FP4 como caminho rápido nas GPUs novas, e por fim a precisão elástica
(ideia 0.10).

### 16.9 Especulação e saída estruturada

SuffixDecoding primeiro (barato, roda na CPU, ótimo para agentes); EAGLE-3 depois; e uma máscara de gramática
no estilo do XGrammar para JSON e tool calls.

### 16.10 Carregar o modelo ("baixar do HF e rodar")

HF Hub + safetensors (mmap) + cópias paralelas, com GPU Direct Storage onde houver (fastsafetensors). Medir a
partida a frio.

### 16.11 Avaliação

- **Métricas:** TTFT, TPOT/ITL, tok/s, % da banda (roofline) por dispositivo, a métrica de Pennycook entre
  fabricantes e a METG do runtime.
- **Comparar com:** llama.cpp, vLLM, MLX e TileInfer.jl.
- **Corretude entre chips:** comparar os logits com tolerância, dando o mesmo texto a todos; tokens idênticos só
  em Float32 (seção 18.5, HEAL).

### 16.12 Arquiteturas candidatas (desenhadas em 13/12/2026)

Os desenhos estão em `desenhos/` (PNG). Nada foi decidido ainda.

| Desenho | O que mostra |
|---|---|
| 1 | as camadas |
| 2 | as três execuções |
| 3 | a divisão entre dispositivos |
| 4 | como decidir e o cronograma |

- **As camadas comuns:**
  - entrada (HF Hub);
  - modelo: ① dispatch no `model_type`, blocos compartilhados, grafo do token;
  - serviço (tokenizer, escalonador de requisições, sampler);
  - executor;
  - Dagger (③ escopos), com memória/KV e comunicação;
  - kernels (② registro + seletor + autotune);
  - hardware.
- **Os três executores:**
  - **A, tasks grossas (MVP):** uma task do Dagger por estágio (um grupo de camadas num dispositivo); os
    kernels são chamados direto dentro dela.
  - **B, região gravada e repetida:** o plano do token é gravado e repetido (Datadeps estático + arena + AOT
    do Julian), de preferência percebendo a repetição sozinho, como o Apophenia.
    - Cuidado: o KV cresce a cada token. O tamanho tem de ir como parâmetro num buffer do dispositivo, e não
      congelado no plano, como o vLLM faz nos CUDA Graphs.
  - **C, executor persistente:** um megakernel portável gerado do grafo do token.
    - Risco principal: a garantia de progresso entre blocos. Ela existe em NVIDIA e AMD (lançamento
      cooperativo) e falta na Apple e na ARM.
- **★ Não são rivais, são degraus:**
  - a A define onde cortar as tasks;
  - a B tira o custo do runtime entre as tasks;
  - a C tira o custo de lançamento dentro delas;
  - o mesmo grafo do token (IR) alimenta as três, então começar pela A não joga nada fora.
- **Conta rápida:**
  - 50 tok/s = 20 ms por token;
  - o Llama 3.2 1B em FP16 lê ~2,5 GB por token, ~2,5 ms numa GPU de 1 TB/s;
  - uma task custa ~55 µs no processo principal e ~1 ms num worker;
  - conclusão: com poucas tasks por token, a A já cabe no orçamento numa GPU. A B e a C servem para ir além
    e para o artigo.
- **O que decide entre elas:**
  - a % da banda que o kernel do decode usa (roofline);
  - a fração do tempo do token gasta em runtime;
  - o que domina esse runtime: o custo das tasks ou os lançamentos de kernel.
  - Os limiares do desenho 4 (~70% da banda, ~10% de runtime) são sugestões para discutir.
- **★ Granularidade automática:** o Dagger junta operações numa task até o trabalho ficar bem maior que o
  custo da task (critério da METG).
- **Divisão entre dispositivos** (desenho 3, números do 1B em FP16, batch 1):
  - PP manda 4 KB por token em cada corte;
  - TP faz 32 all-reduces de 4 KB por token;
  - separar prefill e decode move 32 KB de KV por token (64 MB para um prompt de 2k tokens);
  - entre fabricantes diferentes o NCCL não serve, então o MPI é a base portável.
- **Referências novas:**
  - **Diffuse** (Yadav, Sundram, Lee, Garland, Bauer, Aiken, Kjolstad; ASPLOS'25; arXiv 2406.18109).
    - Fusão dinâmica de tasks e de kernels (JIT em MLIR) no Legion, com cuPyNumeric e Legate Sparse.
    - 1,86× em média (0,93 a 10,7×) em até 128 GPUs.
    - É a granularidade automática já feita num runtime de tasks. <https://arxiv.org/abs/2406.18109>
  - **Sorensen, Donaldson, Batty, Gopalakrishnan, Rakamarić** (OOPSLA'16).
    - Barreira entre workgroups portável: um protocolo descobre quantos blocos rodam ao mesmo tempo e limita
      o lançamento a esse número.
    - Testada em 8 GPUs de 4 fabricantes.
    - O trabalho de Sorensen et al. de 2021 (OOPSLA'21; arXiv 2109.06132) relata que as GPUs Apple e ARM não
      seguem esse modelo de progresso.
    - Vi só os resumos. <https://www.doc.ic.ac.uk/~afd/papers/2016/OOPSLA.pdf>,
      <https://arxiv.org/abs/2109.06132>

## 17. Lacunas: onde pode sair artigo

1. **Um executor persistente (megakernel) portável e genérico.** Hoje todos são NVIDIA e por modelo.
2. **Memória elástica portável, entre modelos e entre dispositivos.** O Prism e o Aegaeon são só CUDA, numa
   GPU ou num cluster homogêneo.
3. **MPI × NCCL (com GIN) × NVSHMEM × RCCL/rocSHMEM por padrão de comunicação do LLM**, dentro de uma engine e
   com escolha automática. O trabalho da UMD é o mais próximo e cobre só o all-reduce.
4. **Serving específico para RLM.** Não achei nenhum.
5. **Um runtime de tasks genérico (AMT) competitivo em inferência.** O StarPU começou pelo treino em CPU, e o
   FlexFlow é o mais próximo.
6. **Colocação heterogênea automática e portável.** O Helix e o prima.cpp estão presos a um formato ou a um
   hardware.
7. **Precisão elástica combinada com ballooning de memória.**
8. **Datadeps estático automático** (tracing no estilo do Apophenia) aplicado ao decode de LLM num runtime de
   tasks.
9. **Algoritmos que evitam comunicação no decode com TP.** Não achei nada.
10. **Uma engine de LLM avaliada com a métrica de portabilidade de desempenho do HPC** em vários fabricantes.
11. **Registro de kernels por multiple dispatch + autotuning dentro de um runtime distribuído.** O TokenSpeed
    tem o registro, mas roda num nó e em Python.

## 18. Avaliação da arquitetura (22/12/2026)

Uma revisão do mapa da seção 16, com medições pequenas e artigos que ainda não estavam aqui. **É proposta para
discutir, nada foi decidido.** As medições são só em CPU, com modelos minúsculos de pesos aleatórios; falta
provar em GPU de verdade. Os scripts estão em `avaliacao_engine/`.

### 18.1 O desenho proposto

O centro da engine é o grafo de tarefas de um token, gravado a partir do próprio código do modelo. Quatro
escolhas independentes, todas por multiple dispatch, dizem como ele roda:

| Escolha | O que decide |
|---|---|
| modelo | o que calcular, lido do `config.json` (o `layer_types` já diz o tipo de cada camada) |
| kernel | como calcular, pelo tipo do peso e do array; o genérico sempre existe |
| dispositivo | onde cada parte roda: um plano que é só uma lista de camadas por dispositivo |
| execução | como o grafo roda: dinâmico, persistente, gravado (B) ou megakernel (C) |

- **O quarto dispatch é o que muda em relação ao desenho atual.** O contrato `step!(exec, desc)` já apontava para
  ele.
- **Tasks persistentes como piso de custo, e não como resposta:** uma task por estágio, viva entre os tokens,
  custa pouco porque tira o Dagger do caminho. A cada token sobra só um `Channel` do Julia, e o escalonador
  deixa de ver o grafo. Como a bolsa FAPESP é justamente sobre representar e escalonar a inferência como grafo
  de tarefas, esse modo serve de referência: a pergunta de pesquisa é chegar perto do custo dele **sem esconder
  o grafo do escalonador**, por exemplo transformando a região gravada em tasks persistentes que o runtime
  continua enxergando (item 1 de 18.4). Na engine, ele pode ser o modo de produção enquanto isso não existe.
- **Mover um estágio é a operação central:** serve para dividir um modelo grande, devolver a VRAM de um modelo
  parado e reagir a um dispositivo que entra ou sai.
- **Estado genérico por camada, e não só KV cache:** pela estimativa de uma leitura automática do código (ainda a
  conferir à mão), cerca de 16 das 56 famílias de modelos que entraram no Transformers em 2026 têm estado
  recorrente.

Cinco regras mantêm a engine geral:

1. Todo modelo roda na CPU com o kernel genérico, que é a referência para conferir os outros.
2. Nenhum arquivo de modelo cita dispositivo, e nenhum kernel cita modelo.
3. O plano é um dado: trocar de máquina muda a lista, e não o código.
4. Ninguém aloca memória fora do registro da engine.
5. Formas fixas nos kernels: o KV dobra quando enche, e uma máscara esconde o que está vazio.

### 18.2 O que foi medido

Julia 1.11.7 no Linux, 4 núcleos, Dagger 0.22.7 (commit `5888e70`, sem os PRs #776, #777 e #782). Os números das
outras notas são de Windows e de outra branch, então compare as proporções, e não os valores absolutos.

| Custo extra por token, um estágio | No mesmo processo | Num worker |
|---|---|---|
| `@spawn` a cada token | 67 µs | 2,3 ms |
| task persistente + canal | 6 µs | 0,15 ms |

Os valores variam entre rodadas: outra, no mesmo processo, deu 93 µs e 4 µs. Nas duas, a task persistente saiu
mais de 10 vezes mais barata.

| O mesmo grafo de 28 camadas | Tasks por token | Custo extra por token |
|---|---|---|
| uma task por operação | 366 | 36 a 41 ms |
| uma task por camada | 28 | ~4 ms |
| dois estágios, tasks novas | 2 | 0,8 a 0,9 ms |
| dois estágios, tasks persistentes | 2 | ~0,5 ms |

- **Portabilidade do código:** o mesmo modelo deu os mesmos 60 tokens em seis distribuições (OpenCL via PoCL, CPU e
  outro processo), inclusive trocando o plano no meio da geração (`contratos.jl`).
- **Onde o KV nasce importa:** um KV de 64 MB criado no processo principal custou 179 ms por token, porque vai e
  volta; criado no worker, 2 ms (`kv_origem.jl`).
- **Um token quase não tem paralelismo:** trabalho total ÷ caminho crítico dá 1,33 no Qwen3-0.6B, 1,39 no Qwen3-8B
  e 2,38 no Qwen3-30B-A3B (`paralelismo_do_grafo.py`). A conta pesa cada tarefa pelos pesos lidos e dá peso zero
  à leitura do KV, que cresce com o contexto, então vale para contextos curtos. O ganho do escalonamento tem de
  vir de vários pedidos, prefill, MoE, especulação ou agentes.

### 18.3 Os 50 tokens/s

O orçamento é de 20 ms por token. Com dois estágios persistentes, o Dagger gasta ~2,5% dele; com uma task por
operação, estoura sozinho. Quem limita é a banda de memória. Este é o piso, só para ler os pesos em FP16:

| Modelo | GB lidos por token | Banda para 50 tokens/s |
|---|---|---|
| Qwen3-0.6B | 1,2 | ~60 GB/s |
| Qwen3-30B-A3B (MoE) | 6,1 | ~304 GB/s |
| Qwen3-8B | 15,1 | ~757 GB/s |

Um modelo denso de 8B nessa velocidade pede GPU de ponta ou quantização.

### 18.4 O que melhorar no Dagger para uma engine

1. **Transformar uma região gravada em tasks persistentes.** É o que o Legion fez (18.5), e junta a A persistente
   com a B.
2. **Tratar a VRAM como recurso gerenciado.** O MemPool hoje cobre RAM e disco.
3. **Tirar idas e voltas da task remota,** começando pelo `isopen(return_queue)`.
4. **Acordar o `spawn_streaming` por evento.** Hoje o laço de espera do buffer dorme 1 ms depois de algumas
   voltas (`RINGBUFFER_PARK_SECONDS` em `src/stream-buffers.jl`), e três estágios em cadeia levaram ~5 ms por valor
   (`streaming.jl`). O `sleep` é proposital: um laço só com `yield()` trava o processo quando as tasks viram
   "sticky", como explica o comentário no código. Trocar por evento precisa manter essa garantia.
5. **Dar controle sobre a conversão de argumentos.** O Dagger converte `Vector` em array do dispositivo sozinho, e a
   engine precisa decidir isso.

### 18.5 Artigos novos

Lidos por trechos, salvo quando dito. A maioria é preprint, e os números são dos autores. Em 23/12/2026 os
títulos e os resumos foram conferidos por busca; o que não aparece no resumo está marcado como "a conferir".

- ★ **On the Duality of Task and Actor Programming Models** (Yadav et al., Stanford e NVIDIA).
  - Compila o grafo de tasks do Legion em atores persistentes, sem mudar as aplicações.
  - Pelo resumo, melhora de 1,3 a 5,0× o strong scaling de aplicações do Legion sem modificá-las. A queda da
    menor task viável (4,6× num nó, para 25 µs) foi lida num trecho e ainda precisa ser conferida no texto.
  - **Para nós:** a base do item 1 de 18.4. <https://arxiv.org/abs/2508.16522>
- ★ **PipeLive** (arXiv 2604.12171).
  - Move camadas entre GPUs com o modelo rodando, com pausas de até ~10 ms: copia enquanto roda e só para para
    enviar o que mudou.
  - Ganho sobre a melhor divisão fixa: 8,65% na latência média e 0,21% no throughput (números a conferir no
    texto; a pausa de ~10 ms está no resumo). Só NVIDIA, e deixa em aberto quando mover.
  - **Para nós:** defender "mover um estágio" pela memória, e não pela velocidade.
    <https://arxiv.org/abs/2604.12171>
- ★ **HEAL** (arXiv 2606.21023, NeurIPS'26).
  - Contra uma referência em FP32, o FP16 mudou de 3,8% a 6,0% das respostas, e o BF16, de 8,0% a 16,5% (média de
    A100, H100 e MI300X; números a conferir no texto, porque o resumo não os traz). A proposta deles chega à
    reprodutibilidade do FP32 com até 6,7× menos custo extra.
  - **Para nós:** "mesmos tokens" não serve de teste entre chips. <https://arxiv.org/abs/2606.21023>
- **KTransformers** (SOSP'25).
  - Parte dos experts na CPU: decode 1,25 a 1,76× mais rápido que o llama.cpp em precisão cheia.
  - **Para nós:** o MoE é um bom segundo modelo, porque é onde o grafo tem o que escalonar.
    <https://dl.acm.org/doi/10.1145/3731569.3764843>
- **DuoDecoding** (arXiv 2503.00784).
  - Rascunho na CPU junto com o modelo na GPU: 1,58× e 2,61× em dois modelos de 7B, contra 1,42× e 1,80× da
    especulação comum.
  - **Para nós:** paralelismo de verdade para um usuário só. <https://arxiv.org/abs/2503.00784>
- **Exact Makespan Bounds…** (arXiv 2610.21815, só o resumo).
  - Fórmula exata do tempo de um pipeline com estágios desiguais.
  - **Para nós:** com um pedido, minimizar a soma dos estágios; com muitos, o estágio mais lento. Com bandas de
    exemplo e sem batching, refazer o plano rendeu no máximo 1,21× (`plano_por_carga.py`).
    <https://arxiv.org/abs/2610.21815>
- **Simuladores:** o StarPU com SimGrid (Stanisic et al., 2015) prevê o tempo com erro abaixo de 6% em álgebra linear
  densa; para LLM, o BLIS (arXiv 2610.14255) tem erro mediano de 6,7%, e o LLMServingSim 2.0 (arXiv 2602.23036)
  simula sobre um grafo de operadores.
  - **Para nós:** testar escalonadores sobre o grafo gravado sem ter as GPUs.
    <https://core.ac.uk/download/49527457.pdf>, <https://arxiv.org/abs/2610.14255>,
    <https://arxiv.org/abs/2602.23036>
- **Throughput-Optimal Scheduling…** (Dai et al., arXiv 2504.07347).
  - Nas hipóteses do artigo, todo escalonador que sempre enche o lote atinge o throughput máximo.
  - **Para nós:** medir latência e memória, e não só throughput. <https://arxiv.org/abs/2504.07347>
- **DaggerFFT** (com o Julian entre os autores, arXiv 2601.12209).
  - Até 2,6× sobre outras bibliotecas em CPU e 1,35× em GPU. Com 256 processos num problema pequeno, o escalonamento
    toma 70,5% do tempo.
  - **Para nós:** a granularidade decide, com dados do próprio Dagger. <https://arxiv.org/abs/2601.12209>
- **A Granularity Characterization of Task Scheduling Effectiveness** (Taghipour Anvari e Kaeli, Northeastern,
  arXiv 2602.20561).
  - Com G = tempo do kernel ÷ custo do runtime, o escalonamento dinâmico compensaria com G > 10 e atrapalharia
    com G ≤ 1. O resumo não cita o Dagger nem esses limites: conferir no texto em que runtime foi medido.
  - **Para nós:** com 67 µs por task local, cada task pede ~0,7 ms de trabalho. <https://arxiv.org/abs/2602.20561>

### 18.6 O diferencial que dá para defender

| Afirmação | Dá? | Por quê |
|---|---|---|
| primeira engine portável | não | llama.cpp; o MAX roda em NVIDIA, AMD e Apple |
| primeira portável em desempenho | não com essas palavras | LlamaWeb (arXiv 2605.20706), backend WebGPU do llama.cpp que se diz portável em desempenho, medido em GPUs de 4 fabricantes, uma por vez |
| primeira sobre um runtime AMT | não | FlexFlow Serve, sobre o Legion, com suporte a NVIDIA e AMD |
| primeira em Julia | não | TileInfer.jl e Jjama3.jl |
| primeira a tratar a inferência como DAG em hardware misto | não, num caso específico | DOPS (arXiv 2607.25498), escalonamento de operadores em sistemas NPU + PIM |
| primeira a misturar fabricantes, ou a mudar a divisão rodando | não, se for uma coisa só | llama.cpp com CUDA + Vulkan; PipeLive |
| **primeira a juntar grafo de tarefas, runtime AMT genérico e multiple dispatch nas quatro escolhas** | **sim, até onde procurei** | nenhum dos trabalhos acima junta as três coisas |

Para dizer "portável em desempenho", falta medir em pelo menos três fabricantes e resumir com a métrica de Pennycook
(16.11). A busca foi feita em 22/12/2026 e vale ser repetida antes de escrever o artigo. A frase do e-mail do Felipe
("primeira inference engine verdadeiramente portável em desempenho por estar implementada em um AMT runtime")
precisa ser ajustada com ele para a versão da última linha da tabela, já que o FlexFlow Serve roda sobre um
runtime AMT e o LlamaWeb já se apresenta como portável em desempenho.
