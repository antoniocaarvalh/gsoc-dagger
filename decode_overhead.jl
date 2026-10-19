# Quanto custa um "token" de decode no Dagger, e quanto disso é o Dagger (não a conta).
#
# Cada token é uma região de Datadeps com L camadas; cada camada faz um matvec dividido em
# P blocos de linhas (um por worker, com o peso morando nele) e uma task que junta os
# pedaços e aplica tanh no worker 1. São L*(P+1) tasks por token, com o mesmo grafo em todo
# token: o caso que "gravar a região e repetir" (dynamic tracing) atacaria.
#
# Uso, dentro desta pasta:
#     julia --project=. -t 2 decode_overhead.jl [D] [L]
# D = dimensão (padrão 1024); com D pequeno (ex.: 16) a conta some e sobra só o custo do Dagger.
using Distributed
addprocs(4; exeflags=`--project=$(Base.active_project()) -t 2`)
@everywhere begin
    using Dagger, LinearAlgebra
    BLAS.set_num_threads(1)
    function junta!(x, ys...)
        off = 0
        for y in ys
            n = length(y)
            x[off+1:off+n] .= tanh.(y)
            off += n
        end
        return
    end
    junta(ys...) = (x = Vector{Float64}(undef, sum(length, ys)); junta!(x, ys...); x)
end
using Statistics, Printf
import Base.ScopedValues: with
Dagger.Sch.EAGER_CONTEXT[] = Context()

const D = parse(Int, get(ARGS, 1, "1024"))
const L = parse(Int, get(ARGS, 2, "8"))
const WS = workers()
const P = length(WS)
const M = D ÷ P
const NTASKS = L * (P + 1)
const AQUEC, TOKENS = 5, 30

# Pesos: W[l][i] (M x D) mora no worker i
Wl = [[rand(M, D) ./ D for _ in 1:P] for _ in 1:L]
W = [[remotecall_fetch(Dagger.tochunk, WS[i], Wl[l][i]) for i in 1:P] for l in 1:L]
x0 = rand(D)

mediana(v) = (s = sort(v); n = length(s); isodd(n) ? s[(n+1)÷2] : (s[n÷2] + s[n÷2+1]) / 2)
function mede(f)
    for _ in 1:AQUEC; f(); end
    ts = [(@elapsed f()) for _ in 1:TOKENS]
    return mediana(ts)
end

# 1. Julia puro, tudo local (o ideal: só a conta)
function token_seq!(x)
    for l in 1:L
        x .= tanh.(vcat((Wl[l][i] * x for i in 1:P)...))
    end
    return x
end
xs = copy(x0)
t_seq = mede(() -> token_seq!(xs))

# 2. Dagger sem Datadeps: tasks encadeadas por resultado (sem planejamento nem slots)
function token_dtask()
    x = Dagger.@spawn scope=Dagger.scope(worker=WS[1]) copy(x0)
    for l in 1:L
        ys = [Dagger.@spawn scope=Dagger.scope(worker=WS[i]) (*)(W[l][i], x) for i in 1:P]
        x = Dagger.@spawn scope=Dagger.scope(worker=WS[1]) junta(ys...)
    end
    return fetch(x)
end
t_dtask = mede(token_dtask)

# 3-5. Datadeps: uma região por token, com os mesmos buffers em todo token
X = remotecall_fetch(Dagger.tochunk, WS[1], copy(x0))
Y = [remotecall_fetch(Dagger.tochunk, WS[i], zeros(M)) for i in 1:P]
function token_datadeps()
    Dagger.spawn_datadeps() do
        for l in 1:L
            for i in 1:P
                Dagger.@spawn scope=Dagger.scope(worker=WS[i]) mul!(Out(Y[i]), In(W[l][i]), In(X))
            end
            Dagger.@spawn scope=Dagger.scope(worker=WS[1]) junta!(InOut(X), map(In, Y)...)
        end
    end
end
taxa(hier) = (hier ? Dagger.DATADEPS_HIER_LAUNCH_NS_PER_TASK : Dagger.DATADEPS_LAUNCH_NS_PER_TASK)[]
resultados = Tuple{String,Float64,Float64}[]
for (nome, sched, hier) in (("Datadeps plano RoundRobin", Dagger.RoundRobinScheduler(), false),
                            ("Datadeps plano Greedy", Dagger.GreedyScheduler(), false),
                            ("Datadeps hierarquico (padrao)", Dagger.RoundRobinScheduler(), true))
    t = with(() -> mede(token_datadeps), Dagger.DATADEPS_SCHEDULER => sched, Dagger.DATADEPS_HIERARCHICAL => hier)
    push!(resultados, (nome, t, taxa(hier) / 1e3))  # lançamento: média móvel do próprio Dagger, us por task
end

@printf("D=%d L=%d P=%d -> %d tasks por token (mediana de %d tokens)\n", D, L, P, NTASKS, TOKENS)
@printf("%-32s %10s %22s %18s\n", "", "por token", "custo Dagger por task", "lancamento/task")
@printf("%-32s %8.2f ms\n", "Julia puro (ideal)", 1e3t_seq)
@printf("%-32s %8.2f ms %18.0f us\n", "Dagger sem Datadeps", 1e3t_dtask, 1e6(t_dtask - t_seq) / NTASKS)
for (nome, t, lanc) in resultados
    @printf("%-32s %8.2f ms %18.0f us %15.0f us\n", nome, 1e3t, 1e6(t - t_seq) / NTASKS, lanc)
end
