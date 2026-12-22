---
tags: [inference-engine, objetivo]
---
# O problema e o objetivo

## O problema
- As engines rápidas (**vLLM**, **SGLang**) são feitas para NVIDIA.
- O **llama.cpp** roda em todo lugar, mas cada backend (CUDA, HIP, Metal, Vulkan, SYCL) é escrito à mão.
- Quem tem **hardware misturado** (uma NVIDIA + uma AMD + um Mac + outra máquina) não consegue dividir um modelo entre eles de forma automática.
- Dor do Julian: reservar VRAM e não conseguir dividir um modelo entre GPUs ou nós.

## O objetivo (em ordem de prioridade)
1. **Portável:** NVIDIA, AMD, Intel, Apple e combinações, sem reescrever o modelo.
2. **Boa velocidade:** ~**50 tokens/s** no decode → **~20 ms por token**.
3. **Usar e melhorar o Dagger:** a engine é o caso de uso que puxa melhorias no runtime.

## A experiência desejada
```julia
modelo = carregar("meta-llama/Llama-3.2-1B")   # baixa do HF, lê config + pesos + tokenizer
gerar(modelo, "Explique o que é um runtime"; max_tokens = 100)
```
No nível de um `ollama run`, mas em Julia e em hardware heterogêneo.

## O que NÃO é o objetivo
- Ser a engine mais rápida do mundo. O llama.cpp e o vLLM vão continuar mais rápidos em uma máquina por muito tempo.

## A diferença para o llama.cpp
> [!quote] Frase
> O llama.cpp porta a **engine** escrevendo um backend para cada hardware; nós portamos o **runtime**, para a mesma engine rodar e se distribuir sozinha em hardware heterogêneo.

| | llama.cpp | Nosso projeto |
|---|---|---|
| Linguagem | C/C++ (ggml) | Julia |
| Portabilidade | um backend por API | um kernel, vários fabricantes (KernelAbstractions) |
| Modelos | converte para GGUF; arquitetura nova = C++ | lê o HF direto; arquitetura nova = arquivo pequeno |
| Dividir entre dispositivos | regras fixas (proporção manual) | o escalonador do Dagger decide pelo custo |
| Velocidade hoje | muito alta | ainda não existe |

Ver: [[05 - Arquitetura do primeiro protótipo]], [[08 - FAPESP x GSoC]]
