# Um grafo, varias execucoes (nao e a engine). Pesos aleatorios, so CPU, um processo.
# Pergunta: o mesmo codigo de modelo gera um grafo que serve para (1) executar de varios
# jeitos, escolhidos por multiple dispatch, e (2) analisar o desempenho sem executar?
# Uso: julia -t 4 --project=<ambiente com Dagger> um_grafo.jl
using Dagger, LinearAlgebra, Random, Statistics, Printf

# ---------- 1. MODELO: escrito uma vez, em cima de poucas operacoes ----------
struct Pesos{M}; q::M; k::M; v::M; o::M; gate::M; up::M; down::M; end
function camada(ctx, p::Pesos, h, l)
    x = norma(ctx, h)
    a = atencao(ctx, l, linear(ctx, p.q, x), linear(ctx, p.k, x), linear(ctx, p.v, x))
    h = soma(ctx, h, linear(ctx, p.o, a))
    x = norma(ctx, h)
    soma(ctx, h, linear(ctx, p.down, porta(ctx, linear(ctx, p.gate, x), linear(ctx, p.up, x))))
end
function modelo(ctx, m, h)
    for (l, p) in enumerate(m.camadas); marca!(ctx, l); h = camada(ctx, p, h, l); end
    marca!(ctx, length(m.camadas)); linear(ctx, m.saida, norma(ctx, h))
end

# ---------- 2. GRAFO: o mesmo codigo, com ctx = Grava(), so anota ----------
struct No; f::Any; deps::Vector{Int}; bytes::Int; camada::Int; end   # bytes = pesos lidos
mutable struct Grava; nos::Vector{No}; camada::Int; end
struct Ref_; id::Int; end                                            # id 0 = entrada do token
marca!(g::Grava, l) = (g.camada = l)
anota!(g::Grava, f, bytes, xs...) = (push!(g.nos, No(f, [x.id for x in xs], bytes, g.camada)); Ref_(length(g.nos)))
linear(g::Grava, W, x) = anota!(g, (s, a) -> W*a, 2*prod(size(W)), x)        # conta em FP16
soma(g::Grava, a, b)   = anota!(g, (s, a, b) -> a .+ b, 0, a, b)
norma(g::Grava, x)     = anota!(g, (s, a) -> a ./ sqrt(sum(abs2, a)/length(a) + 1f-6), 0, x)
porta(g::Grava, a, b)  = anota!(g, (s, a, b) -> max.(a, 0f0) .* b, 0, a, b)
function atencao(g::Grava, l, q, k, v)                               # le e escreve o KV da camada l
    anota!(g, (s, q, k, v) -> begin
        K, V = s.kv[l]; K[:, s.pos] = k; V[:, s.pos] = v; n = s.pos
        e = vec(q' * view(K, :, 1:n)) ./ Float32(sqrt(length(q))); e = exp.(e .- maximum(e)); e ./= sum(e)
        view(V, :, 1:n) * e
    end, 0, q, k, v)
end
grava(m) = (g = Grava(No[], 0); modelo(g, m, Ref_(0)); g.nos)

# ---------- 3. ANALISE: usa o grafo, sem executar ----------
function analisa(nos)
    fim = Int[]
    for n in nos; push!(fim, n.bytes + maximum((d == 0 ? 0 : fim[d] for d in n.deps); init=0)); end
    t = sum(n.bytes for n in nos); (tarefas=length(nos), GB=t/1e9, paralelismo=t/maximum(fim))
end

# ---------- 4. PLANO: a granularidade e so uma chave de agrupamento ----------
struct Plano; nos; grupos::Vector{Vector{Int}}; deps::Vector{Vector{Int}}; saidas::Vector{Vector{Int}}; end
function plano(nos, chave)
    ks = [chave(i, n) for (i, n) in enumerate(nos)]; u = unique(ks); g = [findall(==(k), ks) for k in u]
    dono = [findfirst(==(k), u) for k in ks]
    deps = [sort(unique(d == 0 ? 0 : dono[d] for i in is for d in nos[i].deps if d == 0 || dono[d] != gi)) for (gi, is) in enumerate(g)]
    usa = [Set{Int}() for _ in g]
    for (i, n) in enumerate(nos), d in n.deps; d != 0 && dono[d] != dono[i] && push!(usa[dono[d]], d); end
    push!(usa[dono[end]], length(nos)); Plano(nos, g, deps, sort.(collect.(usa)))
end
struct Valores; d::Dict{Int,Any}; end                                # tipo proprio: o Dagger nao mexe dentro
struct Opaco; x::Any; end
function roda_grupo(op, gi, os, vindos::Valores...)
    p, v = op.x, Dict{Int,Any}(); foreach(x -> merge!(v, x.d), vindos)
    for i in p.grupos[gi]; n = p.nos[i]; v[i] = n.f(os.x, (v[d] for d in n.deps)...); end
    Valores(Dict{Int,Any}(i => v[i] for i in p.saidas[gi]))
end

# ---------- 5. EXECUCAO: o quarto dispatch. Mesmo plano, outro modo ----------
abstract type Modo end
struct Direto <: Modo end                     # sem Dagger: a referencia
struct Dinamico <: Modo end                   # uma task do Dagger por grupo, a cada token
mutable struct Persistente <: Modo; ch; tasks; end   # uma task do Dagger por grupo, viva entre tokens
prepara(m::Modo, p, s) = m
passo!(::Direto, p, s, h) = (r = Valores[]; for gi in eachindex(p.grupos); push!(r, roda_grupo(Opaco(p), gi, Opaco(s), (d == 0 ? Valores(Dict{Int,Any}(0=>h)) : r[d] for d in p.deps[gi])...)); end; r[end].d[length(p.nos)])
function passo!(::Dinamico, p, s, h)
    t = Any[]; op, os = Opaco(p), Opaco(s)
    for gi in eachindex(p.grupos)
        push!(t, Dagger.@spawn roda_grupo(op, gi, os, (d == 0 ? Valores(Dict{Int,Any}(0=>h)) : t[d] for d in p.deps[gi])...))
    end
    fetch(t[end]).d[length(p.nos)]
end
function vive(op, gi, os, ent, sai)
    while (x = take!(ent.x)) !== nothing; put!(sai.x, roda_grupo(op, gi, os, x)); end
end
function prepara(m::Persistente, p, s)        # exige grupos em cadeia (estagios)
    @assert all(gi -> p.deps[gi] == [gi-1], eachindex(p.grupos)) "o modo persistente precisa de estagios em cadeia"
    m.ch = [Channel{Any}(1) for _ in 0:length(p.grupos)]
    m.tasks = [Dagger.@spawn vive(Opaco(p), gi, Opaco(s), Opaco(m.ch[gi]), Opaco(m.ch[gi+1])) for gi in eachindex(p.grupos)]; m
end
passo!(m::Persistente, p, s, h) = (put!(m.ch[1], Valores(Dict{Int,Any}(0=>h))); take!(m.ch[end]).d[length(p.nos)])
fecha(::Modo) = nothing
fecha(m::Persistente) = for (i, t) in enumerate(m.tasks); put!(m.ch[i], nothing); wait(t); end

# ---------- 6. Teste ----------
struct Forma; m::Int; n::Int; end; Base.size(f::Forma) = (f.m, f.n)  # peso sem dados: basta para gravar e analisar
cria(W, L, d, a, kv, ff, voc) = (camadas=[Pesos(W(a,d), W(kv,d), W(kv,d), W(d,a), W(ff,d), W(ff,d), W(d,ff)) for _ in 1:L], saida=W(voc,d))
println("Analise do Qwen3-0.6B so com as formas dos pesos: ", analisa(grava(cria(Forma, 28, 1024, 2048, 1024, 3072, 151936))))
const L, D, VOC, N = 28, 64, 257, 150
r = Xoshiro(1); m = cria((a, b) -> randn(r, Float32, a, b) ./ Float32(sqrt(b)), L, D, D, D, 3D, VOC); emb = randn(r, Float32, D, VOC)
nos = grava(m)
function gera(modo, p)
    s = (kv=[(zeros(Float32, D, N+1), zeros(Float32, D, N+1)) for _ in 1:L], pos=Ref(0)); tok = 5; out = Int[]; ts = Float64[]
    # pos precisa mudar a cada token sem regravar o grafo: vai no estado, nao no plano
    st = Estado(s.kv, 0); modo = prepara(modo, p, st)
    for i in 1:N; st.pos = i; push!(ts, @elapsed(y = passo!(modo, p, st, emb[:, tok]))); tok = argmax(y); push!(out, tok); end
    fecha(modo); out, median(ts[N÷2:end])*1e6
end
mutable struct Estado; kv; pos::Int; end
BLAS.set_num_threads(1)
estagio(k) = (i, n) -> min(k, 1 + (n.camada-1)*k ÷ L)
casos = [("sem Dagger", Direto(), (i,n)->1), ("dinamico, 1 task por operacao", Dinamico(), (i,n)->i), ("dinamico, 1 task por camada", Dinamico(), (i,n)->n.camada),
         ("dinamico, 2 estagios", Dinamico(), estagio(2)), ("persistente, 2 estagios", Persistente(nothing,nothing), estagio(2))]
gera(casos[1][2], plano(nos, casos[1][3])); ref, base = gera(casos[1][2], plano(nos, casos[1][3]))
println("grafo do modelo de teste: ", analisa(nos)); println(length(unique(ref)), " tokens distintos em $N")
@printf("%-32s %5s  %-7s %12s %12s\n", "execucao", "tasks", "iguais?", "us/token", "runtime us")
ok = true
for (nome, modo, ch) in casos
    p = plano(nos, ch); modo isa Direto || gera(modo isa Persistente ? Persistente(nothing,nothing) : modo, p)
    o, t = gera(modo, p); global ok &= o == ref
    @printf("%-32s %5d  %-7s %12.0f %12.0f\n", nome, modo isa Direto ? 0 : length(p.grupos), o == ref, t, t - base); flush(stdout)
end
println(ok ? "TUDO IGUAL" : "DIVERGIU")
