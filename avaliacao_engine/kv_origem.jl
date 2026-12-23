# Quanto custa uma regiao de uma task no worker quando o KV foi criado no processo principal e quando foi
# criado no proprio worker.
# Uso: julia -t 4 --project=<ambiente com Dagger> kv_origem.jl
using Distributed; addprocs(1; exeflags=`--project=$(Base.active_project()) -t 2`)
@everywhere using Dagger
using Printf, Statistics
@everywhere st!(kv)=(kv[1]+=1;nothing)
Dagger.Sch.EAGER_CONTEXT[]=Context()
sc=Dagger.scope(worker=2)
for mb in (1,64), where in (:principal,:worker)
  x=zeros(Float32,mb*2^18); k = where==:worker ? remotecall_fetch(m->Dagger.tochunk(zeros(Float32,m*2^18)),2,mb) : x
  f()=Dagger.spawn_datadeps(()->Dagger.@spawn scope=sc st!(InOut(k)))
  for _ in 1:4; f(); end
  @printf("KV %3d MB criado no %-9s -> regiao de 1 task no worker: %8.2f ms\n",mb,where,1e3median([(@elapsed f()) for _ in 1:9]))
end
