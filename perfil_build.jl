# Onde vai o tempo de `datadeps_build_schedule!` quando o plano já está no
# cache (Greedy, matmul 4096 com blocos de 512)? Amostra o processo principal
# com o profiler do Julia e soma, por função, as amostras que caíram dentro dele.
#
# Uso, dentro desta pasta:
#     julia --project=. -t 2 perfil_build.jl
using Distributed
addprocs(4; exeflags=`--project=$(Base.active_project()) -t 2`)
@everywhere begin
    using Dagger, LinearAlgebra
    BLAS.set_num_threads(1)
end
using Profile, Printf, Statistics
import Base.ScopedValues: with
include(joinpath(@__DIR__, "jev_scheduler.jl"))
include(joinpath(@__DIR__, "cronometro.jl"))
Dagger.Sch.EAGER_CONTEXT[] = Context()

const N, B = 4096, 512
const GRADE = reshape(workers(), 2, 2)
A = rand(Blocks(B, B), Float64, N, N; assignment=GRADE); wait(A)
C = DArray{Float64}(undef, Blocks(B, B), N, N; assignment=GRADE); wait(C)

m = Medicoes()
regiao() = with(() -> (mul!(C, A, A); wait(C)),
                Dagger.DATADEPS_SCHEDULER => Cronometro(Dagger.GreedyScheduler(), m),
                Dagger.DATADEPS_HIERARCHICAL => false)
for _ in 1:4  # compila, planeja (provisório + informado) e enche o cache
    regiao()
end
empty!(m.regiao)

Profile.init(n=10^7, delay=0.0002)
Profile.clear()
const REGIOES = 40
@profile for _ in 1:REGIOES
    regiao()
end
@printf("datadeps_build_schedule! com o plano no cache: mediana %.1f ms por regiao (%d regioes)\n",
        median(m.regiao) / 1e6, length(m.regiao))

# Para cada amostra que caiu dentro de datadeps_build_schedule!, olha só as
# funções DENTRO dela (a pilha vem da folha para a raiz) e conta:
#   - inclusiva: em quantas amostras a função aparece (uma vez por amostra);
#   - própria: em quantas amostras ela é a folha (o código que estava rodando).
dados = Profile.fetch(include_meta=false)  # só endereços, amostras separadas por 0
quadros = Dict{UInt64,Vector{Base.StackTraces.StackFrame}}()
nomes_de(ip) = [string(f.func, " (", basename(string(f.file)), ")") for f in get!(() -> Profile.lookup(ip), quadros, ip)]
contagem = Dict{String,Int}()
propria = Dict{String,Int}()
total = 0
pilha = String[]
function fecha_amostra!(pilha)
    i = findfirst(n -> occursin("datadeps_build_schedule!", n), pilha)
    i === nothing && return
    global total += 1
    dentro = pilha[1:i-1]
    for nome in unique(dentro)
        contagem[nome] = get(contagem, nome, 0) + 1
    end
    folha = isempty(dentro) ? "(o próprio datadeps_build_schedule!)" : first(dentro)
    propria[folha] = get(propria, folha, 0) + 1
end
let i = 1
    while i <= length(dados)
        if dados[i] == 0  # fim de uma amostra (o formato atual termina com metadados e zeros)
            fecha_amostra!(pilha); empty!(pilha)
            while i <= length(dados) && dados[i] == 0
                i += 1
            end
            continue
        end
        append!(pilha, nomes_de(dados[i]))
        i += 1
    end
end
println("amostras dentro de datadeps_build_schedule!: $total")
println("\ninclusivo (a funcao ou o que ela chama):")
for (nome, c) in first(sort(collect(contagem); by=last, rev=true), 30)
    c >= 0.02total && @printf("  %5.1f%%  %s\n", 100c / total, nome)
end
println("\nproprio (codigo rodando na hora da amostra):")
for (nome, c) in first(sort(collect(propria); by=last, rev=true), 15)
    @printf("  %5.1f%%  %s\n", 100c / total, nome)
end
