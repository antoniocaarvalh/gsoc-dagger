---
tags: [arquitetura, prototipo]
---
# Arquitetura do primeiro protótipo

> [!warning] Proposta, não decisão
> Este é o desenho mais simples que cumpre a meta. Nada foi decidido com o Felipe e o Julian ainda.

## As camadas
```mermaid
flowchart TD
    HF["Entrada: repositório do HF<br/>config.json · safetensors · tokenizer.json"]
    REG["① Registro de famílias<br/>dispatch no model_type (llama, qwen2, mistral...)"]
    BLK["Blocos compartilhados<br/>attention GQA · MLP SwiGLU · RMSNorm · RoPE"]
    GRF["Grafo do token<br/>(a mesma IR serve para A, B e C)"]
    SRV["Serviço<br/>tokenizer · fila de pedidos · sampler"]
    DESC["Contrato: descritor do passo<br/>(ideia do Alfredo)"]
    EXE["Executor A: tasks grossas<br/>uma task do Dagger por estágio"]
    DAG["③ Dagger: onde cada estágio roda<br/>memória / KV · comunicação"]
    KER["② Kernels: registro + seletor<br/>KernelAbstractions / bibliotecas do fabricante"]
    HW["Hardware: NVIDIA · AMD · Intel · Apple · CPU"]
    HF --> REG --> BLK --> GRF
    SRV --> DESC --> EXE
    GRF --> EXE --> DAG --> KER --> HW
```

## Os três dispatches (multiple dispatch do Julia)
| Camada | Decide | Exemplo |
|---|---|---|
| ① arquitetura | qual modelo | `forward(::Llama, ...)` vs `forward(::Qwen2, ...)` |
| ② kernel | qual array / quantização | `matvec(::CuArray{Float16}, ...)` vs `matvec(::ROCArray, ...)` |
| ③ processador | onde roda | scope do Dagger: GPU 1, GPU 2, CPU, outra máquina |

## Esboço em Julia (ilustrativo)
```julia
abstract type Familia end
struct Llama <: Familia; cfg::Config; end

familia(cfg) = cfg.model_type == "llama" ? Llama(cfg) : error("família nova")

# contrato fixo entre o serviço e o executor
struct DescritorPasso
    n::Int                  # quantos pedidos no batch
    ids::Vector{Int32}      # tokens de entrada
    pos::Vector{Int32}      # posições (para o RoPE)
    kvlen::Vector{Int32}    # tamanho do KV de cada pedido
end

step!(exec, desc::DescritorPasso)   # executor A, B ou C: o serviço não muda
```

## Os três executores (degraus, não rivais)
| | O que é | Quando |
|---|---|---|
| **A** tasks grossas | uma task por estágio; kernels chamados direto | **MVP** |
| **B** região gravada | grava o plano do token e repete (Datadeps estático + arena + AOT) | depois de medir a A |
| **C** executor persistente | kernel vivo na GPU esperando o descritor | pesquisa |

- A **A** define onde cortar; a **B** tira o custo do runtime entre tasks; a **C** tira o lançamento dentro delas.
- Cuidado na B: o KV cresce a cada token → tamanho vai no descritor, não congelado no plano.

## Dentro e fora do primeiro protótipo
| Dentro | Fora (por enquanto) |
|---|---|
| Llama 3.2 1B em FP16 | quantização |
| uma GPU, depois 2 GPUs (pipeline) | várias máquinas |
| batch 1, depois batch pequeno | batching contínuo, PagedAttention |
| sampler greedy + temperatura + top-p | especulação |
| executor A | B e C |
| medir a barra de tempo por token | MLIR / compilador |

Ver: [[06 - Protótipo passo a passo]], [[09 - Ideias do Alfredo]]
