# Quanto paralelismo existe no grafo de UM token no decode?
# Peso de cada tarefa = parametros lidos (o decode e limitado por banda de memoria).
# Paralelismo medio = trabalho total / caminho critico (limite de Brent para o ganho com infinitos dispositivos).
# Dimensoes copiadas dos config.json do Hugging Face em 22/12/2026.
# Uso: python3 paralelismo_do_grafo.py [outro_config.json ...]
import json, sys
base = dict(head_dim=128, vocab_size=151936)
MODELOS = {
    "Qwen3-0.6B": dict(base, hidden_size=1024, num_attention_heads=16, num_key_value_heads=8, intermediate_size=3072, num_hidden_layers=28),
    "Qwen3-8B": dict(base, hidden_size=4096, num_attention_heads=32, num_key_value_heads=8, intermediate_size=12288, num_hidden_layers=36),
    "Qwen3-30B-A3B (MoE)": dict(base, hidden_size=2048, num_attention_heads=32, num_key_value_heads=4, num_hidden_layers=48,
                                num_experts=128, num_experts_per_tok=8, moe_intermediate_size=768),
}
for arq in sys.argv[1:]:
    MODELOS[arq] = json.load(open(arq))
CUSTO_TASK = 67e-6    # s por task no mesmo processo, medido em avaliacao_engine/custo_por_token.jl (so CPU)
BANDA = 1e12          # bytes/s, uma GPU de ~1 TB/s

def grafo(c):
    """Grafo de um token: {tarefa: (peso, [dependencias])}. Uma tarefa por matriz de peso."""
    d, nh, kv = c["hidden_size"], c["num_attention_heads"], c["num_key_value_heads"]
    dh = c.get("head_dim") or d // nh
    g, antes = {}, []
    for l in range(c["num_hidden_layers"]):
        n = lambda s: f"{l}.{s}"
        g[n("q")] = (d*nh*dh, antes); g[n("k")] = (d*kv*dh, antes); g[n("v")] = (d*kv*dh, antes)
        g[n("o")] = (nh*dh*d, [n("q"), n("k"), n("v")])
        moe = c.get("num_experts", 0)
        copias, m = (c["num_experts_per_tok"], c["moe_intermediate_size"]) if moe else (1, c["intermediate_size"])
        entrada = [n("o")]
        if moe: g[n("router")] = (d*moe, entrada); entrada = [n("router")]
        antes = []
        for e in range(copias):
            g[n(f"gate{e}")] = (d*m, entrada); g[n(f"up{e}")] = (d*m, entrada)
            g[n(f"down{e}")] = (d*m, [n(f"gate{e}"), n(f"up{e}")]); antes.append(n(f"down{e}"))
    g["lm_head"] = (d*c["vocab_size"], antes)
    return g

def analisa(g):
    fim = {}
    for t, (w, deps) in g.items():            # ja esta em ordem topologica
        fim[t] = w + max((fim[x] for x in deps), default=0)
    trabalho, critico = sum(w for w, _ in g.values()), max(fim.values())
    return len(g), trabalho, critico, trabalho/critico

print(f"{'modelo':20} {'tarefas':>7} {'GB/token FP16':>13} {'paralelismo':>11} {'ms/token a 1 TB/s':>18} | custo do runtime em ms: 1 task por matriz, por camada")
for nome, c in MODELOS.items():
    n, w, cp, p = analisa(grafo(c))
    print(f"{nome:20} {n:7d} {2*w/1e9:13.2f} {p:11.2f} {2*w/BANDA*1e3:18.2f} | {n*CUSTO_TASK*1e3:.1f}, {c['num_hidden_layers']*CUSTO_TASK*1e3:.1f}")
