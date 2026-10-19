# Quantas mensagens chegam ao processo principal por task que roda num worker?
# Conta as chamadas, no principal, das funções que atendem `isopen` e `put!` de um
# RemoteChannel vindas de outro processo (o worker do Dagger usa as duas).
# Só para medir: troca métodos do pacote de comunicação NESTE processo, não no repositório.
#
# Uso, dentro desta pasta:
#     julia --project=. -t 2 conta_mensagens.jl
using Distributed
addprocs(2; exeflags=`--project=$(Base.active_project()) -t 2`)
@everywhere using Dagger
Dagger.Sch.EAGER_CONTEXT[] = Context()

const D = parentmodule(Dagger.Sch.remote_do)   # Distributed ou DistributedNext, o que o Dagger usa
println("pacote de comunicacao do Dagger: ", D)
const N_ISOPEN = Threads.Atomic{Int}(0)
const N_PUT = Threads.Atomic{Int}(0)
@eval D begin
    isopen_ref(rid) = (Threads.atomic_add!(Main.N_ISOPEN, 1); isopen(lookup_ref(rid).c))
    function put_ref(rid, caller, args...)
        Threads.atomic_add!(Main.N_PUT, 1)
        rv = lookup_ref(rid)
        put!(rv, args...)
        if myid() == caller && rv.synctake !== nothing
            lock(rv.synctake)
            unlock(rv.synctake)
        end
        nothing
    end
end

const N = 200
w = first(workers())
roda() = foreach(wait, [Dagger.@spawn scope=Dagger.scope(worker=w) identity(i) for i in 1:N])
roda(); roda()   # aquecimento
N_ISOPEN[] = 0; N_PUT[] = 0
t = @elapsed roda()
println("$N tasks vazias no worker $w: $(round(1e6t/N)) us por task")
println("  isopen(RemoteChannel) atendidos no principal: $(N_ISOPEN[])  ($(round(N_ISOPEN[]/N; digits=2)) por task)")
println("  put!(RemoteChannel) atendidos no principal:   $(N_PUT[])  ($(round(N_PUT[]/N; digits=2)) por task)")
