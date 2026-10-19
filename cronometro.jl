# Cronômetro: embrulha um escalonador do Datadeps e mede quanto tempo ele gasta
# DECIDINDO, sem mudar nenhuma decisão.
#   - AOT (Greedy...): por região, `datadeps_build_schedule!` (montar o grafo,
#     procurar plano no cache e planejar) e, dentro dele, só o planejamento
#     (`datadeps_schedule_dag_aot!`, que só roda quando não há plano no cache);
#   - JIT (RoundRobin, Jev...): cada `datadeps_schedule_task`, task por task.
#
# Uso: c = Cronometro(Dagger.GreedyScheduler(), m)   # m = Medicoes(), acumula entre regiões

struct Medicoes
    regiao::Vector{UInt64}   # ns de datadeps_build_schedule!, uma entrada por região
    plano::Vector{UInt64}    # ns de datadeps_schedule_dag_aot!, só quando planeja de verdade
    task::Vector{UInt64}     # ns de datadeps_schedule_task, uma entrada por task decidida JIT
end
Medicoes() = Medicoes(UInt64[], UInt64[], UInt64[])

struct Cronometro{S<:Dagger.DataDepsScheduler} <: Dagger.DataDepsScheduler
    interno::S
    m::Medicoes
end

Base.similar(c::Cronometro) = Cronometro(similar(c.interno), c.m)
# Repassa os ganchos que mudam o comportamento (a lição 58 do AGENTS.md avisa:
# um embrulho que não repassa `datadeps_plan_informed` deixa os planos "às cegas").
Dagger.datadeps_uses_aot(c::Cronometro) = Dagger.datadeps_uses_aot(c.interno)
Dagger.datadeps_plan_informed(c::Cronometro, dag_spec) = Dagger.datadeps_plan_informed(c.interno, dag_spec)

function Dagger.datadeps_build_schedule!(c::Cronometro, pairs::Vector{Dagger.DTaskPair}, all_procs, all_scope; kwargs...)
    t = time_ns()
    r = invoke(Dagger.datadeps_build_schedule!,
               Tuple{Dagger.DataDepsScheduler, Vector{Dagger.DTaskPair}, Any, Any},
               c, pairs, all_procs, all_scope; kwargs...)
    push!(c.m.regiao, time_ns() - t)
    return r
end

function Dagger.datadeps_schedule_dag_aot!(c::Cronometro, schedule, dag_spec, all_procs, all_scope)
    t = time_ns()
    r = Dagger.datadeps_schedule_dag_aot!(c.interno, schedule, dag_spec, all_procs, all_scope)
    push!(c.m.plano, time_ns() - t)
    return r
end

function Dagger.datadeps_schedule_task(c::Cronometro, state, all_procs, all_scope, task_scope, spec, task)
    t = time_ns()
    p = Dagger.datadeps_schedule_task(c.interno, state, all_procs, all_scope, task_scope, spec, task)
    push!(c.m.task, time_ns() - t)
    return p
end
