---
tags: [alfredo, co-design, interface]
---
# Ideias do Alfredo (apresentação da DE1-SoC)

## O trabalho em uma frase
O custo de levar o trabalho até o acelerador pode engolir todo o ganho do acelerador: kernel **6,08×** mais rápido vira **1,28×** na aplicação; com 64 repetições por job, **5,49×**.

## A placa
ARM Cortex-A9 (Linux) + cluster **Snitch** (RISC-V) num FPGA a 18 MHz, ligados por uma ponte de 4 KiB (~14 MB/s). Cada dígito = 200 jobs de GEMM 16×16×16. Só 17% do tempo é conta.

## O que aproveitar na engine
1. **Descritor + campainha:** contrato fixo entre o serviço e o executor (serve para A, B e C). Ver [[05 - Arquitetura do primeiro protótipo]].
2. **Duas janelas alternadas (ping-pong):** preparar o token N+1 enquanto a GPU roda o N → o custo da CPU some atrás da GPU. Parte difícil: o id do próximo token sai da GPU → o sampler escreve direto no próximo descritor.
3. **Barra de tempo por token.** Ver [[07 - Como medir]].
4. **"Um acelerador só acelera perto dos dados":** pesos e KV moram na GPU; pela ponte, só comandos.

## As lições
- A interface é a arquitetura.
- Métricas enganam.
- Decomponha antes de concluir.
- Meça de novo.

## Pergunta para ele
Como o firmware garante que só lê o job depois que o ARM terminou de escrever? (Na GPU, o problema é o mesmo.)
