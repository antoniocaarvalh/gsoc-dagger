"""O melhor plano de camadas muda com o número de pedidos simultâneos.

Tempo de um token por estágio = bytes lidos no estágio / banda do dispositivo.
Um "passo" gera um token para cada um dos M pedidos, que andam em fila pelos
estágios. O tempo do passo é simulado evento a evento e conferido com a fórmula
exata de arXiv:2610.21815 (Teorema 1): soma(t) + (M-1)*max(t).

Hipóteses: decode limitado por banda de memória, rede de graça, um kernel por
vez em cada dispositivo, sem batching. Bandas são exemplos, não medições.
"""
from itertools import product

CAMADAS = 36
GB_CAMADA = 15.14 / CAMADAS          # Qwen3-8B em FP16, de paralelismo_do_grafo.py

# nome, banda GB/s, memória GB para pesos
CENARIOS = {
    "GPU rápida + GPU 4x mais lenta": [("rapida", 1000, 24), ("lenta", 250, 24)],
    "o modelo não cabe na rápida":    [("rapida", 1000, 10), ("lenta", 250, 24)],
    "rápida + média + CPU":           [("rapida", 1000, 12), ("media", 500, 12), ("cpu", 80, 64)],
}

def simula(tempos, M):
    livre = [0.0] * len(tempos)
    for _ in range(M):
        t = 0.0
        for i, d in enumerate(tempos):
            t = max(t, livre[i]) + d
            livre[i] = t
    return livre[-1]

def planos(devs):
    for c in product(range(CAMADAS + 1), repeat=len(devs) - 1):
        r = CAMADAS - sum(c)
        if r < 0:
            continue
        p = (*c, r)
        if all(n * GB_CAMADA <= d[2] for n, d in zip(p, devs)):
            yield p

def tempos(p, devs):
    return [1000 * n * GB_CAMADA / d[1] for n, d in zip(p, devs)]   # ms

if __name__ == "__main__":
    pior = 0.0
    for nome, devs in CENARIOS.items():
        ps = [(p, tempos(p, devs)) for p in planos(devs)]
        for p, t in ps:
            for M in (1, 2, 8, 32):
                f = sum(t) + (M - 1) * max(t)
                pior = max(pior, abs(simula([x for x in t if x > 0], M) - f))
        print(f"\n{nome}: {len(ps)} planos possíveis")
        melhor1 = min(ps, key=lambda x: simula(x[1], 1))
        for M in (1, 2, 4, 8, 32):
            p, t = min(ps, key=lambda x: simula(x[1], M))
            com, fixo = simula(t, M), simula(melhor1[1], M)
            print(f"  M={M:2d}  melhor plano {str(p):14s} {1000*M/com:7.1f} tok/s"
                  f"   plano feito para 1 pedido: {1000*M/fixo:7.1f} tok/s"
                  f"   ganho {fixo/com:4.2f}x   1 pedido neste plano: {sum(t):5.1f} ms/token")
    print(f"\nmaior diferença entre a simulação e a fórmula: {pior:.1e} ms")
