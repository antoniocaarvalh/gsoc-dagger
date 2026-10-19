# Quanto o Datadeps (modo plano) leva pra LANÇAR as tasks de uma região de matmul,
# por escalonador. Usa a própria medição do Dagger: depois de cada região,
# `record_launch_rate!` atualiza DATADEPS_LAUNCH_NS_PER_TASK = 0,7·antiga + 0,3·nova,
# então a medida da região é (nova_media - 0,7·antiga)/0,3.
#
# O laço de lançamento calcula o aliasing de cada argumento; sem o prefetch em lote,
# um escalonador JIT (RoundRobin) pergunta bloco por bloco ao dono, ali dentro.
#
# Uso, dentro desta pasta:
#     julia --project=. -t 2 tempo_lancamento.jl [rotulo]
# Acrescenta em resultados/tempo_lancamento.csv.
using Distributed
# THREADS_WORKER="2,1" sobe cada worker com uma thread interativa a mais.
const THREADS_WORKER = get(ENV, "THREADS_WORKER", "2")
# LAZY=0 abre as conexões entre workers já no início (o padrão do Distributed é abrir na 1a vez que precisam).
addprocs(4; exeflags=`--project=$(Base.active_project()) -t $THREADS_WORKER`, lazy=get(ENV, "LAZY", "1") != "0")
@everywhere begin
    using Dagger, LinearAlgebra
    BLAS.set_num_threads(1)
end
using Printf, Statistics
import Base.ScopedValues: with
Dagger.Sch.EAGER_CONTEXT[] = Context()

const ROTULO = get(ARGS, 1, "sem_rotulo")
const AMOSTRAS = parse(Int, get(ENV, "AMOSTRAS", "8"))
# N e B pelo ambiente (padrão 4096/512); N/B fixo em 8 mantém 512 tasks e o mesmo grafo.
const N = parse(Int, get(ENV, "N", "4096"))
const B = parse(Int, get(ENV, "B", "512"))
const NTASKS = (N ÷ B)^3
# HIER=1 roda no modo hierárquico (o padrão do Dagger); ali o que vale é o tempo da região
const HIER = get(ENV, "HIER", "0") == "1"
const GRADE = reshape(workers(), 2, 2)
const COMMIT = readchomp(`git -C $(pkgdir(Dagger)) rev-parse --short HEAD`)
const SUJO = !isempty(readchomp(`git -C $(pkgdir(Dagger)) status --porcelain --untracked-files=no`))

# Grava os pares (spec, task) de uma região, pra medir o prefetch fora dela.
struct Gravador <: Dagger.DataDepsScheduler
    interno::Dagger.GreedyScheduler
    gravado::Base.RefValue{Any}
end
Dagger.datadeps_uses_aot(g::Gravador) = true
Dagger.datadeps_schedule_dag_aot!(g::Gravador, schedule, dag_spec, all_procs, all_scope) =
    Dagger.datadeps_schedule_dag_aot!(g.interno, schedule, dag_spec, all_procs, all_scope)
function Dagger.datadeps_build_schedule!(g::Gravador, pairs::Vector{Dagger.DTaskPair}, all_procs, all_scope; kwargs...)
    g.gravado[] = copy(pairs)
    return invoke(Dagger.datadeps_build_schedule!,
                  Tuple{Dagger.DataDepsScheduler, Vector{Dagger.DTaskPair}, Any, Any},
                  g, pairs, all_procs, all_scope; kwargs...)
end
const TEM_PREFETCH = isdefined(Dagger, :prefetch_chunk_aliasing!)

function main()
    A = rand(Blocks(B, B), Float64, N, N; assignment=GRADE); wait(A)
    C = DArray{Float64}(undef, Blocks(B, B), N, N; assignment=GRADE); wait(C)
    taxa = HIER ? Dagger.DATADEPS_HIER_LAUNCH_NS_PER_TASK : Dagger.DATADEPS_LAUNCH_NS_PER_TASK
    linhas = String[]
    println("Dagger em $COMMIT$(SUJO ? " (com mudancas nao commitadas)" : "") | rotulo: $ROTULO | threads por worker: $THREADS_WORKER | N=$N B=$B ($NTASKS tasks) | hierarquico=$HIER")
    println("threads do worker 2: ", remotecall_fetch(() -> (Threads.nthreads(:default), Threads.nthreads(:interactive), Threads.threadpool()), 2))
    for (nome, sched) in (("RoundRobin", Dagger.RoundRobinScheduler()), ("Greedy", Dagger.GreedyScheduler()))
        roda() = with(Dagger.DATADEPS_SCHEDULER => sched, Dagger.DATADEPS_HIERARCHICAL => HIER) do
            mul!(C, A, A); wait(C)
        end
        for _ in 1:3; roda(); end  # compila, mede as tasks, guarda o plano do Greedy
        lanc = Float64[]
        for i in 1:AMOSTRAS
            antes = taxa[]
            t = @elapsed roda()
            por_task_ns = (taxa[] - 0.7antes) / 0.3
            push!(lanc, por_task_ns * NTASKS / 1e6)
            push!(linhas, join((Libc.strftime("%Y-%m-%d %H:%M:%S", time()), ROTULO, COMMIT * (SUJO ? "+" : ""),
                                "matmul_$(N)_$(B)", nome, i, NTASKS, round(lanc[end]; digits=3),
                                round(por_task_ns / 1e3; digits=2), round(t; digits=3)), ","))
            @printf("%-10s amostra %2d | lancamento %8.2f ms (%6.1f us/task) | regiao %.3f s\n",
                    nome, i, lanc[end], por_task_ns / 1e3, t)
        end
        @printf("%-10s MEDIANA lancamento %8.2f ms\n", nome, median(lanc))
    end
    # O prefetch roda antes do laço de lançamento, então não entra na medida acima.
    if TEM_PREFETCH && get(ENV, "MEDIR_PREFETCH", "1") == "1"
        g = Gravador(Dagger.GreedyScheduler(), Ref{Any}(nothing))
        with(Dagger.DATADEPS_SCHEDULER => g, Dagger.DATADEPS_HIERARCHICAL => HIER) do
            mul!(C, A, A); wait(C)
        end
        pairs = g.gravado[]
        pre = Float64[]
        for i in 1:30
            t = @elapsed with(() -> Dagger.prefetch_chunk_aliasing!(pairs), Dagger.CHUNK_AINFO_MEMO => Dagger.ChunkAinfoMemo())
            i > 3 && push!(pre, 1e3t)
        end
        @printf("prefetch (antes do laco, qualquer escalonador): mediana %.2f ms\n", median(pre))
        push!(linhas, join((Libc.strftime("%Y-%m-%d %H:%M:%S", time()), ROTULO, COMMIT * (SUJO ? "+" : ""),
                            "matmul_$(N)_$(B)", "prefetch", 0, NTASKS, round(median(pre); digits=3), "", ""), ","))
    end
    arquivo = joinpath(@__DIR__, "resultados", "tempo_lancamento.csv")
    novo = !isfile(arquivo)
    open(arquivo, "a") do io
        novo && println(io, "data_hora,rotulo,commit_dagger,carga,escalonador,amostra,tasks,lancamento_ms,por_task_us,regiao_s")
        foreach(l -> println(io, l), linhas)
    end
    println("Acrescentado em ", arquivo)
end

main()
