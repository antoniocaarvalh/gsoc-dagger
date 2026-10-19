# Quão longe do ideal está a região do Greedy (matmul 4096, tiles 512, modo plano)?
#   1. uma multiplicação 512x512 (BLAS com 1 thread)
#   2. ideal: as 512 multiplicações divididas igualmente nas 8 threads (4 workers x 2), sem cópia nenhuma
#   3. copiar um tile de 2 MB de um worker pra outro (Distributed)
#   4. a região real, com Greedy e com RoundRobin
# Uso: julia --project=. -t 2 limite_greedy.jl
using Distributed
addprocs(4; exeflags=`--project=$(Base.active_project()) -t 2`, lazy=false)
@everywhere begin
    using Dagger, LinearAlgebra, Statistics
    BLAS.set_num_threads(1)
    function uma_gemm(n)
        A = rand(n, n); B = rand(n, n); C = zeros(n, n)
        mul!(C, A, B, 1.0, 1.0)
        return median([(@elapsed mul!(C, A, B, 1.0, 1.0)) for _ in 1:20])
    end
    # `k` multiplicações em cada uma das 2 threads deste worker, ao mesmo tempo
    function lote_gemm(n, k)
        A = rand(n, n); B = rand(n, n)
        return @elapsed @sync for _ in 1:2
            Threads.@spawn begin
                C = zeros(n, n)
                for _ in 1:k
                    mul!(C, A, B, 1.0, 1.0)
                end
            end
        end
    end
    const TILE = Ref{Matrix{Float64}}()
    poe_tile!(n) = (TILE[] = rand(n, n); nothing)
    pega_tile_de(w) = (x = remotecall_fetch(() -> TILE[], w); size(x))
end
using Printf, Statistics
import Base.ScopedValues: with
Dagger.Sch.EAGER_CONTEXT[] = Context()

const N, B = 4096, 512
const NT = (N ÷ B)^3
ws = workers()

t1 = remotecall_fetch(uma_gemm, ws[1], B)
@printf("1. uma multiplicacao %dx%d: %.2f ms (%.1f GFLOPS por thread)\n", B, B, 1e3t1, 2B^3 / t1 / 1e9)

por_thread = NT ÷ (2length(ws))
remotecall_fetch(lote_gemm, ws[1], B, 2)  # aquece
ideais = Float64[]
for _ in 1:3
    ts = Vector{Float64}(undef, length(ws))
    @sync for (i, w) in enumerate(ws)
        @async ts[i] = remotecall_fetch(lote_gemm, w, B, por_thread)
    end
    push!(ideais, maximum(ts))
end
@printf("2. ideal (%d multiplicacoes por thread, 8 threads, sem copia): %.2f s\n", por_thread, median(ideais))

foreach(w -> remotecall_fetch(poe_tile!, w, B), ws)
remotecall_fetch(pega_tile_de, ws[1], ws[2])
copia = median([(@elapsed remotecall_fetch(pega_tile_de, ws[1], ws[2])) for _ in 1:30])
@printf("3. copiar um tile de %.1f MB entre workers: %.2f ms\n", B^2 * 8 / 2^20, 1e3copia)

GRADE = reshape(ws, 2, 2)
A = rand(Blocks(B, B), Float64, N, N; assignment=GRADE); wait(A)
C = DArray{Float64}(undef, Blocks(B, B), N, N; assignment=GRADE); wait(C)
for (nome, sched) in (("Greedy", Dagger.GreedyScheduler()), ("RoundRobin", Dagger.RoundRobinScheduler()))
    roda() = with(Dagger.DATADEPS_SCHEDULER => sched, Dagger.DATADEPS_HIERARCHICAL => false) do
        mul!(C, A, A); wait(C)
    end
    for _ in 1:3; roda(); end
    t = median([(@elapsed roda()) for _ in 1:8])
    @printf("4. regiao real (%s): %.2f s = %.1fx o ideal\n", nome, t, t / median(ideais))
end

# 5. Sem Datadeps: 512 tasks comuns de multiplicação, cada uma presa a um worker que já tem os dados
@everywhere begin
    const MATS = Ref{Tuple{Matrix{Float64},Matrix{Float64},Vector{Matrix{Float64}}}}()
    # Um C por thread: duas tasks no mesmo worker não escrevem na mesma matriz
    prepara!(n) = (MATS[] = (rand(n, n), rand(n, n), [zeros(n, n) for _ in 1:Threads.maxthreadid()]); nothing)
    function gemm_local!()
        A, B, Cs = MATS[]
        mul!(Cs[Threads.threadid()], A, B, 1.0, 1.0)
        return nothing
    end
end
foreach(w -> remotecall_fetch(prepara!, w, B), ws)
sem_dd() = foreach(wait, [Dagger.@spawn scope=Dagger.scope(worker=ws[mod1(i, length(ws))]) gemm_local!() for i in 1:NT])
sem_dd(); t5 = median([(@elapsed sem_dd()) for _ in 1:5])
@printf("5. %d tasks comuns de multiplicacao (sem Datadeps, sem copia): %.2f s = %.1fx o ideal\n", NT, t5, t5 / median(ideais))
vazias() = foreach(wait, [Dagger.@spawn scope=Dagger.scope(worker=ws[mod1(i, length(ws))]) identity(i) for i in 1:NT])
vazias(); t6 = median([(@elapsed vazias()) for _ in 1:5])
@printf("6. %d tasks vazias: %.2f s = %.2f ms por task\n", NT, t6, 1e3t6 / NT)
