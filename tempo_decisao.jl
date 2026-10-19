# Quanto tempo cada escalonador gasta DECIDINDO (não executando), região por região.
# Responde à pergunta do Julian: "how long does each JIT query take compared to Greedy?"
#
# Uso, dentro desta pasta:
#     julia --project=. -t 2 tempo_decisao.jl
# O Jev roda só com respostas do cache (MODO_CACHE = :so_cache): não chama a API.
# A latência da API sem cache vem das chamadas reais guardadas em cache/respostas.jsonl.
using Distributed

const NWORKERS, NTHREADS = 4, 2
addprocs(NWORKERS; exeflags=`--project=$(Base.active_project()) -t $NTHREADS`)
@everywhere begin
    using Dagger, LinearAlgebra
    BLAS.set_num_threads(1)
end
using Statistics, Printf
import Base.ScopedValues: with
include(joinpath(@__DIR__, "jev_scheduler.jl"))
include(joinpath(@__DIR__, "cronometro.jl"))
Dagger.Sch.EAGER_CONTEXT[] = Context()

const N, B = 4096, 512
const REGIOES = 6
const GRADE = reshape(workers(), 2, 2)

blocos() = (A = rand(Blocks(B, B), Float64, N, N; assignment=GRADE); wait(A); A)
vazia() = (C = DArray{Float64}(undef, Blocks(B, B), N, N; assignment=GRADE); wait(C); C)
spd() = (G = blocos(); A = vazia(); mul!(A, G, G'); wait(A); A)

const CARGAS = [
    "matmul"   => (prepara=() -> (blocos(), vazia()), roda=((A, C),) -> (mul!(C, A, A); wait(C))),
    "cholesky" => (prepara=() -> (spd(),),           roda=((A,),) -> wait(cholesky(A).factors)),
]
const ESCALONADORES = [
    "RoundRobin"   => () -> Dagger.RoundRobinScheduler(),
    "Greedy"       => () -> Dagger.GreedyScheduler(),
    "JevDesempate" => () -> JevScheduler(instrucoes=INSTRUCOES_DESEMPATE),
]

function main()
    MODO_CACHE[] = :so_cache
    linhas = String[]
    @printf("%-9s %-13s %-7s | %6s %13s %15s %14s | %9s\n", "carga", "escalonador", "regiao",
            "tasks", "decidir (ms)", "por task (us)", "planejar (ms)", "regiao (s)")
    for (carga, c) in CARGAS
        dados = c.prepara()
        for _ in 1:2  # compilação, fora das medições
            with(() -> c.roda(dados), Dagger.DATADEPS_SCHEDULER => Dagger.RoundRobinScheduler(),
                 Dagger.DATADEPS_HIERARCHICAL => false)
        end
        for (nome, faz) in ESCALONADORES
            m = Medicoes()
            for r in 1:REGIOES
                n_regiao, n_plano, n_task = length(m.regiao), length(m.plano), length(m.task)
                s = faz()
                t_regiao = @elapsed with(() -> c.roda(dados),
                                         Dagger.DATADEPS_SCHEDULER => Cronometro(s, m),
                                         Dagger.DATADEPS_HIERARCHICAL => false)
                if s isa JevScheduler && s.falhas > 0
                    println("  ATENCAO: $(s.falhas) decisoes do Jev fora do cache nesta regiao (foram para o RoundRobin)")
                end
                ns_regiao = sum(m.regiao[n_regiao+1:end]; init=UInt64(0))
                ns_task = sum(m.task[n_task+1:end]; init=UInt64(0))
                ns_plano = sum(m.plano[n_plano+1:end]; init=UInt64(0))
                tasks = length(m.task) - n_task
                decidir_ms = (ns_regiao + ns_task) / 1e6
                # Por task: o tempo total de decisão da região dividido pelas tasks da região.
                total_tasks = carga == "matmul" ? 512 : 156
                @printf("%-9s %-13s %-7d | %6d %13.2f %15.1f %14.2f | %9.3f\n", carga, nome, r, tasks,
                        decidir_ms, 1000decidir_ms / total_tasks, ns_plano / 1e6, t_regiao)
                push!(linhas, join((carga, nome, r, tasks, round(decidir_ms; digits=3),
                                    round(1000decidir_ms / total_tasks; digits=2),
                                    round(ns_plano / 1e6; digits=3), round(t_regiao; digits=4)), ","))
            end
        end
    end

    # Latência das chamadas reais à API feitas pelo escalonador (sem cache).
    lat = Float64[]
    for linha in eachline(ARQUIVO_CACHE)
        isempty(strip(linha)) && continue
        reg = JSON3.read(linha)
        st = reg.pedido.state
        st isa JSON3.Object && haskey(st, :task) && startswith(String(st.task), "call to the function") &&
            push!(lat, Float64(reg.latencia_ms))
    end
    @printf("\nJev sem cache (chamada real a API, %d medicoes): mediana %.0f ms | 10%% mais rapidas < %.0f ms | 10%% mais lentas > %.0f ms\n",
            length(lat), median(lat), quantile(lat, 0.1), quantile(lat, 0.9))

    arquivo = joinpath(@__DIR__, "resultados", "tempo_decisao.csv")
    open(arquivo, "w") do io
        println(io, "carga,escalonador,regiao,tasks_decididas_jit,decidir_ms,decidir_por_task_us,planejar_ms,regiao_s")
        foreach(l -> println(io, l), linhas)
    end
    println("Gravado em ", arquivo)
end

main()
