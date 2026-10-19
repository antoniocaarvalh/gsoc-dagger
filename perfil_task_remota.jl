# Onde vai a CPU quando o Dagger roda tasks vazias num worker? Perfila o principal e o
# worker ao mesmo tempo e mostra as funções do Dagger/Distributed/Serialization que mais
# aparecem (sem contar as amostras paradas esperando).
#
# Uso, dentro desta pasta:
#     julia --project=. -t 2 perfil_task_remota.jl
using Distributed
addprocs(1; exeflags=`--project=$(Base.active_project()) -t 2`, env=["SEM_FILTRO" => get(ENV, "SEM_FILTRO", "0")])
@everywhere using Dagger, Profile
Dagger.Sch.EAGER_CONTEXT[] = Context()

const N = 2000
w = first(workers())
roda() = foreach(wait, [Dagger.@spawn scope=Dagger.scope(worker=w) identity(i) for i in 1:N])
roda(); roda()

@everywhere function top_funcoes(n)
    data, lidict = Profile.retrieve()
    io = IOBuffer()
    Profile.print(IOContext(io, :displaysize => (1000, 220)), data, lidict; format=:flat, sortedby=:count, mincount=20, noisefloor=0)
    linhas = split(String(take!(io)), '\n')
    # Só funções do Dagger, do Distributed e da serialização; fora as de espera
    keep = ENV["SEM_FILTRO"] == "1" ? filter(l -> occursin(r".jl", l), linhas) : filter(l -> occursin(r"Dagger|Distributed|Serialization|MemPool", l) &&
                       !occursin(r"\bwait\b|poll|task_done_hook|sleep|take_buffered|Doorbell", l), linhas)
    return join(last(keep, n), '\n')
end
@everywhere Profile.init(n=10^7, delay=0.0005)
remotecall_fetch(() -> (Profile.clear(); Profile.start_timer(); nothing), w)
Profile.clear()
t = @elapsed Profile.@profile roda()
remotecall_fetch(() -> (Profile.stop_timer(); nothing), w)
println("$N tasks em $(round(t; digits=2)) s ($(round(1e6t/N)) us por task)\n")
println("===== PRINCIPAL (colunas: amostras, %, arquivo:linha, funcao) =====")
println(top_funcoes(30))
println("\n===== WORKER =====")
println(remotecall_fetch(top_funcoes, w, 30))
