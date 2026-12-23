# Latencia do spawn_streaming com 3 estagios em cadeia: tempo entre entregar um vetor de 4 KB e receber a saida.
# Uso: julia -t 4 --project=<ambiente com Dagger> streaming.jl
using Dagger, Printf, Statistics
Dagger.Sch.EAGER_CONTEXT[]=Context()
const I=Channel{Any}(4); const O=Channel{Any}(4)
t=Dagger.spawn_streaming() do
  a=Dagger.@spawn (()->(x=take!(I); x===nothing ? Dagger.finish_stream(nothing) : x))()
  b=Dagger.@spawn (h->(h=copy(h);h[1]+=1f0;h))(a)
  c=Dagger.@spawn (h->(put!(O,h);nothing))(b)
  (a,b,c)
end
h=zeros(Float32,1024)
rt()=(put!(I,h);take!(O))
for _ in 1:50; rt(); end
v=sort([(@elapsed rt()) for _ in 1:300])
@printf("spawn_streaming 3 estagios: med %.1f us p95 %.1f us\n",1e6median(v),1e6v[285]); flush(stdout); exit()
