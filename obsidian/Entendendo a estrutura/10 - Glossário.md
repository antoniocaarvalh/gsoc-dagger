---
tags: [glossario]
---
# Glossário

| Termo | Em uma linha |
|---|---|
| **Runtime** | o "gerente" que decide onde, quando e como cada parte do programa roda |
| **Task** | um pedaço de trabalho que o runtime escalona |
| **Kernel** | função que roda na GPU |
| **Prefill / decode** | processar o prompt inteiro / gerar um token por vez |
| **Logits** | uma nota para cada token do vocabulário |
| **Sampler** | escolhe o próximo token a partir das probabilidades |
| **q, k, v** | o que procuro / minha etiqueta / o que entrego |
| **KV cache** | os k e v dos tokens antigos, guardados |
| **GQA** | menos cabeças de k/v que de q → KV menor |
| **RoPE** | posição codificada como rotação de q e k |
| **Roofline** | gráfico teto (conta) × rampa (banda) |
| **Intensidade aritmética** | FLOPs por byte movido |
| **Memory-bound** | preso esperando a memória |
| **CUDA / ROCm / oneAPI / Metal** | plataformas de GPU da NVIDIA / AMD / Intel / Apple |
| **HIP / SYCL** | linguagens de kernel da AMD / Intel |
| **NCCL / RCCL** | comunicação entre GPUs NVIDIA / AMD |
| **NVSHMEM / rocSHMEM** | acesso direto à memória de outra GPU |
| **MPI** | padrão de comunicação entre processos; funciona entre fabricantes |
| **KernelAbstractions (KA)** | escrever um kernel uma vez para vários fabricantes, em Julia |
| **Datadeps** | dependências In/Out/InOut entre tasks no Dagger |
| **TP / PP** | dividir cada camada entre GPUs / dividir as camadas entre GPUs |
| **MLIR** | infraestrutura de compiladores com vários níveis (dialetos) |
| **Reactant.jl** | compila Julia via MLIR (StableHLO) |
| **Megakernel / executor persistente** | um kernel que fica vivo na GPU e roda o modelo inteiro |
| **METG** | granularidade mínima de task para o runtime compensar |
