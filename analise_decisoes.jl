# Compara cada decisão que o Jev tomou como escalonador (guardadas no cache)
# com a do oráculo, que responde pela conta exata de cópias. Não chama a API.
#
# Uso, dentro desta pasta:
#     julia --project=. analise_decisoes.jl
# Grava resultados/decisoes_jev.csv (uma linha por padrão perguntado).
using Dagger
include(joinpath(@__DIR__, "jev_scheduler.jl"))

paradict(x::JSON3.Object) = Dict{String,Any}(string(k) => paradict(v) for (k, v) in x)
paradict(x::JSON3.Array) = Any[paradict(v) for v in x]
paradict(x) = x

lugar(a) = startswith(a["stored_on"], "process ") ? parse(Int, a["stored_on"][9:end]) : nothing
custo(state, p) = sum((a["access"] == "read only" ? 1 : 2) for a in state["arguments"]
                      if lugar(a) !== nothing && lugar(a) != p; init=0)
abrevia(a) = (a["access"] == "read only" ? "r" : a["access"] == "write only" ? "w" : "rw") * "@" *
             (lugar(a) === nothing ? "?" : string(lugar(a)))

linhas = NamedTuple[]
for linha in eachline(ARQUIVO_CACHE)
    isempty(strip(linha)) && continue
    reg = JSON3.read(linha)
    state = reg.pedido.state
    (state isa JSON3.Object && haskey(state, :task) && startswith(String(state.task), "call to the function")) || continue
    st = paradict(state)
    perguntas = paradict(reg.pedido.questions)
    a = reg.resposta.answers.processo
    jev = parse(Int, last(split(String(a.choice), "_")))
    orac = parse(Int, last(split(oraculo_localidade(st, perguntas).answers.processo.choice, "_")))
    funcao = match(r"`(.*)`", st["task"]).captures[1]
    versao = endswith(perguntas["processo"]["instructions"], "stays home.") ? "desempate" : "original"
    push!(linhas, (versao=versao, funcao=funcao, padrao=join(abrevia.(st["arguments"]), " "),
                   jev=jev, confianca=Float64(a.confidence), oraculo=orac,
                   copias_jev=custo(st, jev), copias_oraculo=custo(st, orac),
                   latencia_ms=Float64(reg.latencia_ms)))
end

println("padroes perguntados pelo escalonador: $(length(linhas))")
for v in ("original", "desempate")
    ls = filter(l -> l.versao == v, linhas)
    isempty(ls) && continue
    iguais = count(l -> l.jev == l.oraculo, ls)
    # "Mesmo custo" = o Jev escolheu outro processo, mas com o mesmo número de cópias.
    mesmo_custo = count(l -> l.jev != l.oraculo && l.copias_jev == l.copias_oraculo, ls)
    println("instrucoes $v: $(length(ls)) padroes | mesma escolha do oraculo: $iguais | ",
            "outra escolha com o mesmo custo: $mesmo_custo | pior que o oraculo: $(length(ls) - iguais - mesmo_custo)")
end

println("\npor funcao (piores = escolheu algo com mais copias que o oraculo):")
for f in sort(unique(l.funcao for l in linhas))
    ls = filter(l -> l.funcao == f, linhas)
    piores = count(l -> l.copias_jev > l.copias_oraculo, ls)
    @printf("  %-16s %3d padroes | %3d piores | copias a mais no total: %d\n", f, length(ls), piores,
            sum(l -> l.copias_jev - l.copias_oraculo, ls))
end

println("\nconfianca x acerto (acerto = mesmo custo do oraculo):")
for (lo, hi) in ((0.0, 0.5), (0.5, 0.7), (0.7, 0.85), (0.85, 0.95), (0.95, 1.01))
    ls = filter(l -> lo <= l.confianca < hi, linhas)
    isempty(ls) && continue
    ok = count(l -> l.copias_jev == l.copias_oraculo, ls)
    @printf("  confianca %.2f-%.2f: %3d padroes, %3d acertos (%.0f%%)\n", lo, min(hi, 1.0), length(ls), ok, 100ok / length(ls))
end

arquivo = joinpath(@__DIR__, "resultados", "decisoes_jev.csv")
open(arquivo, "w") do io
    println(io, "instrucoes,funcao,padrao,processo_jev,confianca,processo_oraculo,copias_jev,copias_oraculo,latencia_ms")
    for l in linhas
        println(io, join((l.versao, l.funcao, "\"$(l.padrao)\"", l.jev, l.confianca, l.oraculo,
                          l.copias_jev, l.copias_oraculo, l.latencia_ms), ","))
    end
end
println("\nGravado em ", arquivo)
