---
tags: [medicao, metodo]
---
# Como medir

## A barra de tempo por token (ideia do slide 11 do Alfredo)
Para cada token, separar:
`conta na GPU | custo do Dagger | lançamentos de kernel | transferências | espera`

## Métricas
- **tok/s** e **ms por token** (decode); **TTFT** (tempo até o primeiro token, prefill).
- **% da banda** no decode: `(bytes lidos por token ÷ tempo do token) ÷ banda do chip`.
- **% do pico** no prefill.
- **Fração do token gasta em runtime.**
- **Portabilidade de desempenho (Pennycook):** média harmônica das eficiências em cada plataforma.

## Disciplina (as lições do Alfredo + as nossas)
1. **Decomponha antes de concluir:** escreva o tempo como produto ou soma de fatores (o 30× = 51 ÷ 10 × 5,75 dele).
2. **Meça de novo:** números mudam quando se mede melhor.
3. **Métricas enganam:** IPC/ocupação alta não quer dizer tok/s alto.
4. **Diga o que você igualou:** mesmo hardware, mesmo batch, mesma precisão.
5. **Comparações justas:** ambientes gêmeos e ordem ABBA.

Ver: [[03 - Roofline e onde vai o tempo]]
