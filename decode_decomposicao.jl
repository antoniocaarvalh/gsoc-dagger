# Onde vai o tempo de um "token" de decode no Dagger? Cada experimento isola uma parte.
# Usa D=16 (a conta é ~zero), então tudo que aparece é custo do runtime.
#
# Uso, dentro desta pasta:
#     julia --project=. -t 2 decode_decomposicao.jl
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
end
using Statistics, Printf
import Base.ScopedValues: with
Dagger.Sch.EAGER_CONTEXT[] = Context()

const D, LMAX = 16, 8
const WS = workers()
const P = length(WS)
const M = D ÷ P
const AQUEC, AMOSTRAS = 3, 15
mediana(v) = (s = sort(v); n = length(s); isodd(n) ? s[(n+1)÷2] : (s[n÷2] + s[n÷2+1]) / 2)
mede(f) = (for _ in 1:AQUEC; f(); end; mediana([(@elapsed f()) for _ in 1:AMOSTRAS]))
pedaco(w, a) = remotecall_fetch(Dagger.tochunk, w, a)

# Dados: pesos distribuídos (W[l][i] no worker i) e uma cópia de tudo no worker 1
Wd = [[pedaco(WS[i], rand(M, D)) for i in 1:P] for _ in 1:LMAX]
W1 = [[pedaco(WS[1], rand(M, D)) for i in 1:P] for _ in 1:LMAX]
X  = pedaco(WS[1], rand(D))
Y  = [pedaco(WS[i], zeros(M)) for i in 1:P]
Y1 = [pedaco(WS[1], zeros(M)) for i in 1:P]
Xl = [pedaco(WS[1], rand(D)) for _ in 1:LMAX]                       # um X por camada
Yl = [[pedaco(WS[i], zeros(M)) for i in 1:P] for _ in 1:LMAX]       # um Y por camada

# Uma região = um token. encadeia=false dá a cada camada seus próprios X e Y (camadas independentes).
function regiao(L; W=Wd, Ys=Y, onde=i -> WS[i], encadeia=true)
    Dagger.spawn_datadeps() do
        for l in 1:L
            x  = encadeia ? X : Xl[l]
            ys = encadeia ? Ys : Yl[l]
            for i in 1:P
                Dagger.@spawn scope=Dagger.scope(worker=onde(i)) mul!(Out(ys[i]), In(W[l][i]), In(x))
            end
            Dagger.@spawn scope=Dagger.scope(worker=WS[1]) junta!(InOut(x), map(In, ys)...)
        end
    end
end

# Dagger puro (sem Datadeps), tudo no worker 1
function cadeia_dtask(n)
    t = Dagger.@spawn scope=Dagger.scope(worker=WS[1]) identity(0)
    for _ in 2:n
        t = Dagger.@spawn scope=Dagger.scope(worker=WS[1]) identity(t)
    end
    return fetch(t)
end
indep_dtask(n) = foreach(wait, [Dagger.@spawn scope=Dagger.scope(worker=WS[1]) identity(i) for i in 1:n])

const NT = LMAX * (P + 1)
res = with(Dagger.DATADEPS_SCHEDULER => Dagger.RoundRobinScheduler(), Dagger.DATADEPS_HIERARCHICAL => false) do
    r = Pair{String,Float64}[]
    push!(r, "regiao vazia" => mede(() -> Dagger.spawn_datadeps(() -> nothing)))
    for L in (1, 2, 4, 8)
        push!(r, "cadeia L=$L" => mede(() -> regiao(L)))
    end
    push!(r, "L=8 sem cadeia" => mede(() -> regiao(8; encadeia=false)))
    push!(r, "L=8 sem copias (tudo no worker 1)" => mede(() -> regiao(8; W=W1, Ys=Y1, onde=_ -> WS[1])))
    push!(r, "Dagger puro: $NT tasks em cadeia" => mede(() -> cadeia_dtask(NT)))
    push!(r, "Dagger puro: $NT tasks independentes" => mede(() -> indep_dtask(NT)))
    r
end

println("D=$D, $P workers, $(P+1) tasks por camada (mediana de $AMOSTRAS)")
for (nome, t) in res
    @printf("%-40s %8.2f ms\n", nome, 1e3t)
end
# Reta tempo = fixo + inclinação*L, pelos pontos L=1,2,4,8
Ls = [1, 2, 4, 8]; ts = [last(res[findfirst(==("cadeia L=$L"), first.(res))]) for L in Ls]
incl = sum((Ls .- mean(Ls)) .* (ts .- mean(ts))) / sum((Ls .- mean(Ls)) .^ 2)
@printf("\nreta das cadeias: fixo %.2f ms + %.2f ms por camada\n", 1e3(mean(ts) - incl * mean(Ls)), 1e3incl)
