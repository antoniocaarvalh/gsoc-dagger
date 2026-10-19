# Para onde vai o tempo do laço de lançamento do Datadeps (modo plano)?
# Precisa do Dagger com a instrumentação TEMPORÁRIA (contadores `_LP_*`), que o
# script aplica_instrumentacao.py põe e tira. Sem ela, este script não roda.
#
# Também mede quanto custa só submeter um `@spawn` simples, pra comparar com o
# custo por submissão dentro do laço.
#
# Uso, dentro desta pasta:
#     N=4096 B=512 julia --project=. -t 2 perfil_lancamento.jl [rotulo]
# Acrescenta em resultados/perfil_lancamento.csv.
using Distributed
addprocs(4; exeflags=`--project=$(Base.active_project()) -t 2`)
@everywhere begin
    using Dagger, LinearAlgebra
    BLAS.set_num_threads(1)
end
using Printf, Statistics
import Base.ScopedValues: with
Dagger.Sch.EAGER_CONTEXT[] = Context()
isdefined(Dagger, :_lp_get) || error("Dagger sem a instrumentação temporária (rode aplica_instrumentacao.py aplica)")

const ROTULO = get(ARGS, 1, "sem_rotulo")
const AMOSTRAS = parse(Int, get(ENV, "AMOSTRAS", "5"))
const N = parse(Int, get(ENV, "N", "4096"))
const B = parse(Int, get(ENV, "B", "512"))
const NTASKS = (N ÷ B)^3
const GRADE = reshape(workers(), 2, 2)

const ETAPAS = Dict(
    1 => "decidir (JIT)",
    2 => "populate_task_info! (aliasing dos args)",
    3 => "get_or_generate_slot! (slot no destino)",
    4 => "compute_remainder_for_arg!",
    5 => "enqueue_copy_to! (tudo da copia)",
    6 => "syncdeps",
    7 => "submeter a task de usuario",
    8 => "add_writer!/add_reader!",
    9 => "distribute_task! inteiro",
    10 => "  generate_slot! (todas as chamadas)",
    11 => "  submeter a task de copia (@spawn)",
    12 => "  aliasing remoto (memo vazia)",
    13 => "  cache de objetos remoto",
    15 => "  move_rewrap no worker de origem",
    16 => "  alocar no worker de destino",
    17 => "  alocar direto (chamada remota)",
    18 => "  caminho direto inteiro",
)

somar(a, b) = (a[1] .+ b[1], a[2] .+ b[2])
function coleta()
    mestre = Dagger._lp_get()
    ws = map(w -> remotecall_fetch(Dagger._lp_get, w), workers())
    return mestre, reduce(somar, ws)
end
reseta() = (Dagger._lp_reset!(); foreach(w -> remotecall_fetch(Dagger._lp_reset!, w), workers()))

function main()
    A = rand(Blocks(B, B), Float64, N, N; assignment=GRADE); wait(A)
    C = DArray{Float64}(undef, Blocks(B, B), N, N; assignment=GRADE); wait(C)
    linhas = String[]
    agora() = Libc.strftime("%Y-%m-%d %H:%M:%S", time())

    # Custo de só submeter um @spawn simples (sem Datadeps), com os workers parados
    for _ in 1:3
        ts = [Dagger.@spawn identity(i) for i in 1:NTASKS]; foreach(wait, ts)
    end
    sub = Float64[]
    for _ in 1:5
        t = @elapsed (ts = [Dagger.@spawn identity(i) for i in 1:NTASKS])
        foreach(wait, ts)
        push!(sub, 1e6t / NTASKS)
    end
    @printf("@spawn simples: %.1f us por submissao (mediana de 5 lotes de %d)\n", median(sub), NTASKS)
    push!(linhas, join((agora(), ROTULO, N, B, "nenhum", 0, "spawn_simples", "mestre", round(median(sub) * NTASKS / 1e3; digits=3), NTASKS), ","))

    println("N=$N B=$B ($NTASKS tasks) | modo plano | rotulo: $ROTULO")
    for (nome, sched) in (("RoundRobin", Dagger.RoundRobinScheduler()), ("Greedy", Dagger.GreedyScheduler()))
        roda() = with(Dagger.DATADEPS_SCHEDULER => sched, Dagger.DATADEPS_HIERARCHICAL => false) do
            mul!(C, A, A); wait(C)
        end
        for _ in 1:3; roda(); end
        acum_m = (zeros(Int, 20), zeros(Int, 20)); acum_w = (zeros(Int, 20), zeros(Int, 20))
        regioes = Float64[]
        for i in 1:AMOSTRAS
            reseta()
            push!(regioes, @elapsed roda())
            m, w = coleta()
            acum_m = somar(acum_m, m); acum_w = somar(acum_w, w)
            for k in sort(collect(keys(ETAPAS)))
                for (proc, (ns, n)) in (("mestre", m), ("workers", w))
                    n[k] == 0 && continue
                    push!(linhas, join((agora(), ROTULO, N, B, nome, i, k, proc, round(ns[k] / 1e6; digits=3), n[k]), ","))
                end
            end
            push!(linhas, join((agora(), ROTULO, N, B, nome, i, "regiao", "mestre", round(1e3regioes[end]; digits=3), 1), ","))
        end
        @printf("\n===== %s | regiao mediana %.2f s | por regiao (media de %d):\n", nome, median(regioes), AMOSTRAS)
        @printf("%-45s %-8s %10s %8s %10s\n", "etapa", "onde", "ms", "vezes", "us/vez")
        for k in sort(collect(keys(ETAPAS)))
            for (proc, (ns, n)) in (("mestre", acum_m), ("workers", acum_w))
                n[k] == 0 && continue
                @printf("%-45s %-8s %10.1f %8.0f %10.1f\n", ETAPAS[k], proc, ns[k] / 1e6 / AMOSTRAS, n[k] / AMOSTRAS, ns[k] / 1e3 / n[k])
            end
        end
        bytes = acum_m[1][14] / AMOSTRAS; ncop = acum_m[2][14] / AMOSTRAS
        @printf("copias por regiao: %.0f (%.2f por task de usuario), %.2f MB cada em media, %.0f MB no total\n",
                ncop, ncop / NTASKS, ncop > 0 ? bytes / ncop / 2^20 : 0.0, bytes / 2^20)
    end
    arquivo = joinpath(@__DIR__, "resultados", "perfil_lancamento.csv")
    novo = !isfile(arquivo)
    open(arquivo, "a") do io
        novo && println(io, "data_hora,rotulo,N,B,escalonador,amostra,etapa,processo,ms,vezes")
        foreach(l -> println(io, l), linhas)
    end
    println("Acrescentado em ", arquivo)
end

main()
