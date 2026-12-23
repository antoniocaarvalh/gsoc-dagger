# Custo do Dagger por token, com kernels vazios: funcao direta, @spawn, spawn_datadeps e task persistente.
# Uso: julia -t 4 --project=<ambiente com Dagger> custo_por_token.jl local|remote <repeticoes>
#      (os numeros da secao 18 do PESQUISA_INFERENCIA.md usam 200 a 300 repeticoes)
using Distributed
const REMOTE = ARGS[1]=="remote"
REMOTE && addprocs(1; exeflags=`--project=$(Base.active_project()) -t 2`)
@everywhere using Dagger
using Printf, Statistics
@everywhere begin
  busy(us) = (t=time_ns(); while time_ns()-t < 1000us; end)
  stage!(h,kv,us) = (busy(us); @inbounds kv[1]+=1; @inbounds h[1]+=1f0; nothing)
  stage(h,kv,us) = (busy(us); h=copy(h); h[1]+=1f0; h)
  function loop(inp,out,us)
    kv=zeros(Float32,1024); n=0
    while true
      h=take!(inp); h===nothing && (put!(out,nothing); return n)
      busy(us); h[1]+=1f0; n+=1; put!(out,h)
    end
  end
end
Dagger.Sch.EAGER_CONTEXT[]=Context()
const W = REMOTE ? 2 : 1
const sc = Dagger.scope(worker=W)
const N=parse(Int,ARGS[2])
function med(f; warm=30)
  for _ in 1:warm; f(); end
  GC.gc(); t=[(@elapsed f()) for _ in 1:N]; sort!(t)
  (1e6median(t), 1e6t[ceil(Int,.95N)])
end
rep(n,(m,p))=(@printf("%-6s %-46s med %9.1f us  p95 %9.1f us\n",ARGS[1],n,m,p); flush(stdout))
mk(x)=REMOTE ? remotecall_fetch(Dagger.tochunk,W,x) : x
for S in (1,2)
  h0=zeros(Float32,1024); kv=zeros(Float32,1024)
  rep("S=$S funcao direta", med(()->(h=h0; for s in 1:S; h=stage(h,kv,0);end;h)))
  rep("S=$S @spawn em cadeia + fetch", med(()->(h=h0; for s in 1:S; h=Dagger.@spawn scope=sc stage(h,kv,0);end;fetch(h))))
  H=mk(zeros(Float32,1024)); K=[mk(zeros(Float32,1024)) for _ in 1:S]
  rep("S=$S spawn_datadeps por token", med(()->Dagger.spawn_datadeps(()->for s in 1:S; Dagger.@spawn scope=sc stage!(InOut(H),InOut(K[s]),0);end)))
  ch=[REMOTE ? RemoteChannel(()->Channel{Any}(4), i==S+1 ? 1 : W) : Channel{Any}(4) for i in 1:S+1]
  ts=[Dagger.@spawn scope=sc loop(ch[s],ch[s+1],0) for s in 1:S]
  rep("S=$S task persistente + canal", med(()->(put!(ch[1],h0);take!(ch[S+1]))))
  put!(ch[1],nothing); take!(ch[S+1]); foreach(fetch,ts)
end
