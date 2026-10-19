# Micro-benchmark de `datadeps_build_schedule!`: grava as tasks de uma região
# de verdade (matmul e cholesky, modo plano) e depois só monta o DAGSpec várias
# vezes, sem executar nada. Serve de régua antes/depois das otimizações.
#
# Uso, dentro desta pasta:
#     julia --project=. -t 2 bench_dagspec.jl [rotulo]
# Acrescenta o resultado em resultados/bench_dagspec.csv com o `rotulo` dado
# (ex.: "antes", "lote", "tipos") e o commit atual do Dagger.
using Distributed
addprocs(4; exeflags=`--project=$(Base.active_project()) -t 2`)
@everywhere begin
    using Dagger, LinearAlgebra
    BLAS.set_num_threads(1)
end
using BenchmarkTools, Printf, Statistics
import Base.ScopedValues: with
Dagger.Sch.EAGER_CONTEXT[] = Context()

const ROTULO = get(ARGS, 1, "sem_rotulo")
const N, B = 4096, 512
const GRADE = reshape(workers(), 2, 2)
blocos() = (A = rand(Blocks(B, B), Float64, N, N; assignment=GRADE); wait(A); A)
vazia() = (C = DArray{Float64}(undef, Blocks(B, B), N, N; assignment=GRADE); wait(C); C)

# Escalonador que só grava o que o Datadeps passa para o planejamento e deixa
# o Greedy decidir (repassando os ganchos que mudam comportamento).
struct Gravador <: Dagger.DataDepsScheduler
    interno::Dagger.GreedyScheduler
    gravado::Base.RefValue{Any}
end
Dagger.datadeps_uses_aot(g::Gravador) = true
Dagger.datadeps_plan_informed(g::Gravador, dag_spec) = Dagger.datadeps_plan_informed(g.interno, dag_spec)
Dagger.datadeps_schedule_dag_aot!(g::Gravador, schedule, dag_spec, all_procs, all_scope) =
    Dagger.datadeps_schedule_dag_aot!(g.interno, schedule, dag_spec, all_procs, all_scope)
function Dagger.datadeps_build_schedule!(g::Gravador, pairs::Vector{Dagger.DTaskPair}, all_procs, all_scope; kwargs...)
    g.gravado[] = (copy(pairs), copy(all_procs), all_scope)
    return invoke(Dagger.datadeps_build_schedule!,
                  Tuple{Dagger.DataDepsScheduler, Vector{Dagger.DTaskPair}, Any, Any},
                  g, pairs, all_procs, all_scope; kwargs...)
end

function grava(roda)
    g = Gravador(Dagger.GreedyScheduler(), Ref{Any}(nothing))
    with(roda, Dagger.DATADEPS_SCHEDULER => g, Dagger.DATADEPS_HIERARCHICAL => false)
    return g.gravado[]
end

# Uma "região" de planejamento: memo de aliasing nova, como o spawn_datadeps faz.
# Nas versões em que o distribute_tasks! pede o aliasing em lote antes de planejar
# (prefetch_chunk_aliasing!), faz o mesmo, pra medir o mesmo trabalho.
const TEM_PREFETCH = isdefined(Dagger, :prefetch_chunk_aliasing!)
monta(sched, pairs, procs, scope; cache=true) =
    with(Dagger.CHUNK_AINFO_MEMO => Dagger.ChunkAinfoMemo()) do
        TEM_PREFETCH && Dagger.prefetch_chunk_aliasing!(pairs)
        Dagger.datadeps_build_schedule!(sched, pairs, procs, scope; cache)
    end

# Com PERFIL=1, em vez de medir, amostra `monta` com o profiler e mostra onde vai o tempo.
using Profile
function perfil(sched, pairs, procs, scope; repeticoes=300)
    Profile.init(n=10^7, delay=0.0005)
    Profile.clear()
    @profile for _ in 1:repeticoes
        monta(sched, pairs, procs, scope)
    end
    dados = Profile.fetch(include_meta=false)
    cache_quadros = Dict{UInt64,Vector{Base.StackTraces.StackFrame}}()
    nomes(ip) = [string(f.func, " (", basename(string(f.file)), ":", f.line, ")")
                 for f in get!(() -> Profile.lookup(ip), cache_quadros, ip)]
    inclusiva, propria = Dict{String,Int}(), Dict{String,Int}()
    total = 0
    pilha = String[]
    fecha!() = begin
        i = findfirst(n -> startswith(n, "datadeps_build_schedule!") || startswith(n, "#datadeps_build_schedule!"), pilha)
        if i !== nothing
            total += 1
            dentro = pilha[1:i-1]
            foreach(n -> inclusiva[n] = get(inclusiva, n, 0) + 1, unique(dentro))
            folha = isempty(dentro) ? "(proprio datadeps_build_schedule!)" : first(dentro)
            propria[folha] = get(propria, folha, 0) + 1
        end
        empty!(pilha)
    end
    for ip in dados
        ip == 0 ? (isempty(pilha) || fecha!()) : append!(pilha, nomes(ip))
    end
    println("amostras dentro de datadeps_build_schedule!: $total")
    println("inclusivo:")
    for (n, c) in first(sort(collect(inclusiva); by=last, rev=true), 25)
        @printf("  %5.1f%%  %s\n", 100c / total, n)
    end
    println("proprio:")
    for (n, c) in first(sort(collect(propria); by=last, rev=true), 20)
        @printf("  %5.1f%%  %s\n", 100c / total, n)
    end
end

const COMMIT = readchomp(`git -C $(pkgdir(Dagger)) rev-parse --short HEAD`)
const SUJO = !isempty(readchomp(`git -C $(pkgdir(Dagger)) status --porcelain --untracked-files=no`))

function main()
    A, C = blocos(), vazia()
    S = (G = blocos(); X = vazia(); mul!(X, G, G'); wait(X); X)
    cargas = [
        "matmul"   => () -> (mul!(C, A, A); wait(C)),
        "cholesky" => () -> wait(cholesky(S).factors),
    ]
    linhas = String[]
    println("Dagger em $COMMIT$(SUJO ? " (com mudancas nao commitadas)" : "") | rotulo: $ROTULO")
    for (carga, roda) in cargas
        for _ in 1:3  # compila e enche as medições usadas pelo Greedy
            with(roda, Dagger.DATADEPS_SCHEDULER => Dagger.GreedyScheduler(), Dagger.DATADEPS_HIERARCHICAL => false)
        end
        pairs, procs, scope = grava(roda)
        sched = Dagger.GreedyScheduler()
        monta(sched, pairs, procs, scope)  # garante que o plano está no cache do Greedy
        if get(ENV, "PERFIL", "") == "1"
            println("\n===== perfil: $carga (com plano no cache)")
            perfil(sched, pairs, procs, scope)
            continue
        end
        for (caso, cache) in (("com plano no cache", true), ("so montar (sem cache)", false))
            b = @benchmark monta($sched, $pairs, $procs, $scope; cache=$cache) samples=30 evals=1 seconds=60
            med = median(b)
            @printf("%-9s %-22s | %4d tasks | mediana %8.2f ms | min %8.2f ms | %8d alocacoes | %8.2f MB\n",
                    carga, caso, length(pairs), med.time / 1e6, minimum(b).time / 1e6, med.allocs, med.memory / 2^20)
            push!(linhas, join((Libc.strftime("%Y-%m-%d %H:%M:%S", time()), ROTULO, COMMIT * (SUJO ? "+" : ""),
                                carga, "\"$caso\"", length(pairs), round(med.time / 1e6; digits=3),
                                round(minimum(b).time / 1e6; digits=3), med.allocs, round(med.memory / 2^20; digits=3)), ","))
        end
    end
    isempty(linhas) && return
    arquivo = joinpath(@__DIR__, "resultados", "bench_dagspec.csv")
    novo = !isfile(arquivo)
    open(arquivo, "a") do io
        novo && println(io, "data_hora,rotulo,commit_dagger,carga,caso,tasks,mediana_ms,min_ms,alocacoes,memoria_mb")
        foreach(l -> println(io, l), linhas)
    end
    println("Acrescentado em ", arquivo)
end

main()
