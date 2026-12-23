# Teste dos contratos da arquitetura (nao e a engine). Pesos aleatorios, modelo minusculo.
# Pergunta: o mesmo codigo de modelo da os mesmos tokens em qualquer divisao, e da para
# mover um estagio de lugar no meio da geracao?
# Dispositivos: CPU (Array) e OpenCL via PoCL (CLArray), que roda na CPU mas passa pelo
# mesmo caminho de uma GPU no Dagger: outro tipo de array, outra memoria, kernels compilados.
# Uso: julia -t 4 --project=<ambiente com Dagger, OpenCL, pocl_jll, Adapt, KernelAbstractions> contratos.jl denso|hibrido|encoder
using Distributed
addprocs(1; exeflags=`--project=$(Base.active_project()) -t 2`)
@everywhere using pocl_jll, OpenCL, Dagger, Adapt, KernelAbstractions, LinearAlgebra
@everywhere begin
const KA = KernelAbstractions
const Host = Vector{Any}

# ---------- 1. MODELO: so diz o que calcular. Nenhuma linha cita dispositivo. ----------
abstract type Mixer end
struct Attention{causal,M,F} <: Mixer; q::M; k::M; v::M; o::M; freq::F; nh::Int; end
struct Recurrent{M,V} <: Mixer; w::M; a::V; o::M; end
Attention{C}(q,k,v,o,f,nh) where C = Attention{C,typeof(q),typeof(f)}(q,k,v,o,f,nh)
struct Block{X<:Mixer,M}; mix::X; up::M; gate::M; down::M; end
Adapt.adapt_structure(t, m::Attention{C}) where C = Attention{C}(adapt(t,m.q),adapt(t,m.k),adapt(t,m.v),adapt(t,m.o),adapt(t,m.freq),m.nh)
Adapt.@adapt_structure Recurrent
Adapt.@adapt_structure Block

# registro: layer_types do config.json -> bloco (familia nova = metodo novo)
W(r,m,n) = randn(r, Float32, m, n) ./ Float32(sqrt(n))
freqs(d) = Float32[10000f0^(-2f0*(i-1)/d) for i in 1:d÷2]
att(C,r,c) = (d=c["hidden_size"]; nh=c["num_attention_heads"]; Attention{C}(W(r,d,d),W(r,d,d),W(r,d,d),W(r,d,d),freqs(d÷nh),nh))
mixer(::Val{:full_attention}, r, c)          = att(true, r, c)
mixer(::Val{:bidirectional_attention}, r, c) = att(false, r, c)
mixer(::Val{:linear_attention}, r, c) = (d=c["hidden_size"]; Recurrent(W(r,d,d), rand(r,Float32,d).*0.5f0.+0.4f0, W(r,d,d)))
block(r,c,t) = (d=c["hidden_size"]; Block(mixer(Val(Symbol(t)),r,c), W(r,2d,d), W(r,2d,d), W(r,d,2d)))

# ---------- 2. ESTADO por camada: cada bloco diz o seu. KV cresce sob demanda. ----------
abstract type LayerState end
mutable struct KVState{A,I} <: LayerState; k::A; v::A; ix::I; len::Int; end   # ix = 1:capacidade, para a mascara
mutable struct RecurrentState{A} <: LayerState; s::A; end
struct NoState <: LayerState end
const GROW = 32
indices(be, n) = adapt(be, reshape(Float32.(1:n),1,1,n))
zerosd(be, dims...) = (a = KA.allocate(be, Float32, dims...); fill!(a, 0f0); a)
state(be, m::Attention{true}) = (dh=size(m.q,1)÷m.nh; KVState(zerosd(be,dh,m.nh,GROW), zerosd(be,dh,m.nh,GROW), indices(be,GROW), 0))
state(be, m::Attention{false}) = NoState()
state(be, m::Recurrent) = RecurrentState(zerosd(be, size(m.w,1)))
function grow!(s::KVState)
    c = size(s.k,3); s.len < c && return
    be = get_backend(s.k)
    for f in (:k,:v)
        old = getfield(s,f); new = zerosd(be, size(old,1), size(old,2), 2c)
        copyto!(view(new,:,:,1:c), old); setfield!(s, f, new)
    end
    s.ix = indices(be, 2c)
end
bytes(s::KVState)=sizeof(s.k)+sizeof(s.v); bytes(s::RecurrentState)=sizeof(s.s); bytes(::NoState)=0
Adapt.adapt_structure(t, s::KVState) = KVState(adapt(t,s.k),adapt(t,s.v),adapt(t,s.ix),s.len)
Adapt.adapt_structure(t, s::RecurrentState) = RecurrentState(adapt(t,s.s))

# ---------- 3. FORWARD: so operacoes de array, sem indexar elemento a elemento ----------
rms(x) = x ./ sqrt.(sum(abs2, x; dims=1) ./ Float32(size(x,1)) .+ 1f-6)
function rope(x, f, pos)            # x: (dh, nh, T), pos: (1,1,T) no dispositivo
    h = size(x,1)÷2; th = reshape(f,h,1,1) .* pos
    a = x[1:h,:,:]; b = x[h+1:2h,:,:]
    vcat(a.*cos.(th) .- b.*sin.(th), b.*cos.(th) .+ a.*sin.(th))
end
heads(m, w, h) = reshape(w*h, size(w,1)÷m.nh, m.nh, size(h,2))
# Formas fixas: a atencao le a capacidade inteira e mascara o que ainda esta vazio. Fatiar
# K[:,:,1:len] muda a forma a cada token, e o PoCL recompila (~0,75 s por token medido).
function attend(m, q, K, V, ix=nothing, len=0f0)   # q:(dh,nh,T)  K,V:(dh,nh,L)
    dh,nh,T = size(q); L = size(K,3)
    s = sum(reshape(q,dh,nh,1,T) .* reshape(K,dh,nh,L,1); dims=1) ./ Float32(sqrt(dh))
    ix === nothing || (s = ifelse.(reshape(ix,1,1,L,1) .<= len, s, -Inf32))
    e = exp.(s .- maximum(s; dims=3)); p = e ./ sum(e; dims=3)
    m.o * reshape(sum(p .* reshape(V,dh,nh,L,1); dims=3), dh*nh, T)
end
function mix!(m::Attention{true}, st::KVState, h, pos)
    grow!(st); q = rope(heads(m,m.q,h),m.freq,pos); k = rope(heads(m,m.k,h),m.freq,pos); st.len += 1
    copyto!(view(st.k,:,:,st.len:st.len), k); copyto!(view(st.v,:,:,st.len:st.len), heads(m,m.v,h))
    attend(m, q, st.k, st.v, st.ix, Float32(st.len))
end
mix!(m::Attention{false}, ::NoState, h, pos) = attend(m, rope(heads(m,m.q,h),m.freq,pos), rope(heads(m,m.k,h),m.freq,pos), heads(m,m.v,h))
mix!(m::Recurrent, st::RecurrentState, h, pos) = (st.s .= m.a .* st.s .+ (1f0 .- m.a) .* vec(m.w*h); m.o * reshape(st.s,:,1))
function fwd!(b::Block, st, h, pos)
    h = h .+ mix!(b.mix, st, rms(h), pos); x = rms(h)
    h .+ b.down * (max.(b.gate*x, 0f0) .* (b.up*x))
end

# ---------- 4. ESTAGIO: task persistente do Dagger. Tambem nao cita fabricante. ----------
# O Dagger converte argumentos Vector para o array do dispositivo. Um vetor de blocos viraria
# CLArray{Block}, inutil. O envelope impede isso, e o estagio copia os pesos ele mesmo.
struct Envelope; x; end
function stage(eb::Envelope, es::Envelope, inbox, outbox)
  blocks, states = eb.x, es.x
  try
    be = Dagger.gpu_kernel_backend()                       # o Dagger diz onde estou
    B = [adapt(be, b) for b in blocks]
    S = states === nothing ? Any[state(be, b.mix) for b in B] : Any[adapt(be, s) for s in states]
    put!(outbox, (:pronto, string(typeof(B[1].up).name.name)))
    while true
        msg = take!(inbox)
        if msg[1] === :passo
            h = adapt(be, msg[2]); pos = adapt(be, reshape(Float32.(msg[3]),1,1,:))
            for i in eachindex(B); h = fwd!(B[i], S[i], h, pos); end
            put!(outbox, (:passo, Array(h), msg[3]))       # Array(h) sincroniza o dispositivo
        else                                               # :mover -> devolve o estado e termina
            put!(outbox, (:estado, Any[adapt(Array, s) for s in S], sum(bytes, S; init=0))); return nothing
        end
    end
  catch e
    put!(outbox, (:erro, sprint(showerror, e, catch_backtrace())[1:min(end,3000)])); return nothing
  end
end
end

# ---------- 5. PLANO e um dado: (camadas, onde). Mover = parar, copiar, relancar. ----------
const CPUDEV = Dagger.scope(worker=1, thread=2); const CLDEV = Dagger.scope(worker=1, cl_device=1); const NO2 = Dagger.scope(worker=2)
nome(s) = s===CPUDEV ? "CPU" : s===CLDEV ? "OpenCL" : "outro processo"
pega(c) = (m=take!(c); m[1]===:erro ? error(m[2]) : m)
mutable struct Run; plan; ch; tasks; kinds; end
function start(model, plan; states=nothing)
    ch=[RemoteChannel(()->Channel{Any}(2),1) for _ in 1:2length(plan)]; kinds=String[]; tasks=Any[]
    for (i,(ls,dev)) in enumerate(plan)
        push!(tasks, Dagger.@spawn scope=dev stage(Envelope(model.blocks[ls]), Envelope(states===nothing ? nothing : states[ls]), ch[2i-1], ch[2i]))
        push!(kinds, pega(ch[2i])[2])
    end
    Run(plan, ch, tasks, kinds)
end
function step(r, h, pos)
    for i in eachindex(r.plan); put!(r.ch[2i-1], (:passo,h,pos)); h = pega(r.ch[2i])[2]; end; h
end
function stop(r)
    st=Any[]; b=0
    for i in eachindex(r.plan); put!(r.ch[2i-1], (:mover,)); m=pega(r.ch[2i]); append!(st,m[2]); b+=m[3]; fetch(r.tasks[i]); end; st,b
end
using Random, Printf
model(c) = (r=Xoshiro(1); (emb=W(r,c["hidden_size"],c["vocab_size"]).*4, blocks=[block(r,c,t) for t in c["layer_types"]]))
function generate(m, plan, prompt, n; trocar=nothing)
    r=start(m,plan); toks=copy(prompt); logits=nothing; tm=0.0; kinds=copy(r.kinds)
    for p in 1:length(prompt)+n-1
        if trocar!==nothing && p==trocar[1]
            tm=@elapsed begin; st,_=stop(r); r=start(m,trocar[2];states=st); end; append!(kinds,r.kinds)
        end
        h=step(r, m.emb[:,toks[p]:toks[p]], [p]); logits=vec(m.emb'*rms(h))
        p>=length(prompt) && push!(toks, argmax(logits))
    end
    _,b=stop(r); (toks[length(prompt)+1:end], logits, b, tm, kinds)
end
base=Dict("hidden_size"=>64,"num_attention_heads"=>4,"vocab_size"=>257)
casos=["denso"=>fill("full_attention",4), "hibrido (3 recorrentes : 1 atencao)"=>["linear_attention","linear_attention","linear_attention","full_attention"]]
prompt=[5,17,99,3]; N=60; ok=true; const QUAL=ARGS[1]
fim(c)=(flush(stdout); rmprocs(workers()); ccall(:_exit,Cvoid,(Cint,),c))
if QUAL != "encoder"
    nm,lt=casos[QUAL=="denso" ? 1 : 2]
    m=model(merge(base,Dict("layer_types"=>lt))); ref=generate(m,[(1:4,CPUDEV)],prompt,N)
    println("== $nm: ", length(unique(ref[1])), " tokens distintos em $N; estado no fim ", ref[3]/1024, " KiB"); flush(stdout)
    A=[(1:4,CPUDEV)]; B=[(1:2,CPUDEV),(3:4,CLDEV)]
    for (d,p,tr) in (("1 estagio OpenCL",[(1:4,CLDEV)],nothing), ("CPU + OpenCL",B,nothing), ("CPU + outro processo",[(1:2,CPUDEV),(3:4,NO2)],nothing),
                     ("OpenCL + CPU + outro processo",[(1:1,CLDEV),(2:3,CPUDEV),(4:4,NO2)],nothing),
                     ("CPU, vira CPU+OpenCL no passo 30",A,(30,B)), ("CPU+OpenCL, vira outro processo no passo 30",B,(30,[(1:4,NO2)])))
        g=generate(m,p,prompt,N;trocar=tr); eq=g[1]==ref[1]; er=maximum(abs.(g[2].-ref[2]))/maximum(abs.(ref[2])); global ok&=eq
        @printf("%-46s tokens iguais: %-5s  erro rel. %.1e  %s%s\n", d, eq, er, join(g[5],","), tr===nothing ? "" : @sprintf("  troca %.0f ms",1e3g[4])); flush(stdout)
    end
else
    m=model(merge(base,Dict("layer_types"=>fill("bidirectional_attention",4)))); X=m.emb[:,1:20]
    enc(p)=begin r=start(m,p); h=step(r,X,collect(1:20)); st,b=stop(r); (h,b) end
    a,ba=enc([(1:4,CPUDEV)]); b,_=enc([(1:2,CPUDEV),(3:4,CLDEV)]); er=maximum(abs.(a.-b))/maximum(abs.(a)); ok=er<1e-4
    @printf("== encoder: estado %d bytes, erro rel. CPU x CPU+OpenCL %.1e\n", ba, er)
end
println(ok ? "TUDO IGUAL" : "DIVERGIU"); fim(ok ? 0 : 1)
