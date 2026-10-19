# Por que uma task do Dagger custa ~1 ms? Separa a rede (mensagens entre processos) do
# escalonador (o trabalho do processo principal para cada task).
#
# Uso, dentro desta pasta:
#     julia --project=. -t 2 custo_por_task.jl
using Distributed
addprocs(4; exeflags=`--project=$(Base.active_project()) -t 2`)
@everywhere using Dagger
using Statistics, Printf
Dagger.Sch.EAGER_CONTEXT[] = Context()

const N = 200
mediana(v) = (s = sort(v); n = length(s); isodd(n) ? s[(n+1)÷2] : (s[n÷2] + s[n÷2+1]) / 2)
mede(f; rep=7) = (f(); f(); mediana([(@elapsed f()) for _ in 1:rep]))
w = first(workers())

# 1. O custo de UMA mensagem de ida e volta entre processos (a "latência de RPC")
t_rpc = mede(() -> for _ in 1:N; remotecall_fetch(identity, w, nothing); end) / N
# 2. Um worker colocando algo num RemoteChannel do principal (o caminho do resultado)
canal = RemoteChannel(() -> Channel{Any}(Inf), 1)
t_put = mede(() -> remotecall_fetch(c -> (for _ in 1:N; put!(c, 1); end), w, canal); rep=5) / N
while isready(canal); take!(canal); end

# 3-6. Tasks vazias: no PRÓPRIO processo principal (sem rede) e num worker
indep(onde) = foreach(wait, [Dagger.@spawn scope=Dagger.scope(worker=onde) identity(i) for i in 1:N])
function cadeia(onde)
    t = Dagger.@spawn scope=Dagger.scope(worker=onde) identity(0)
    for _ in 2:N
        t = Dagger.@spawn scope=Dagger.scope(worker=onde) identity(t)
    end
    fetch(t)
end
t_ind_loc = mede(() -> indep(1)) / N
t_ind_rem = mede(() -> indep(w)) / N
t_cad_loc = mede(() -> cadeia(1)) / N
t_cad_rem = mede(() -> cadeia(w)) / N

@printf("mensagem ida e volta (remotecall_fetch)          %7.0f us\n", 1e6t_rpc)
@printf("worker -> RemoteChannel do principal (put!)      %7.0f us\n", 1e6t_put)
println()
@printf("%-28s %16s %16s\n", "task vazia, por task", "no principal", "num worker")
@printf("%-28s %13.0f us %13.0f us\n", "independentes ($N)", 1e6t_ind_loc, 1e6t_ind_rem)
@printf("%-28s %13.0f us %13.0f us\n", "em cadeia ($N)", 1e6t_cad_loc, 1e6t_cad_rem)
