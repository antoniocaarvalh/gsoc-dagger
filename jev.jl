# Cliente de modelos de decisão (por enquanto, o Jev da TypeSafe).
#
# Uso:
#     include("jev.jl")
#     r = pergunta(JEV, state, Dict("urgente" => noul("Is this urgent?")))
#     r.answers.urgente.noul      # -> 0.98
#     resumo_uso()                # chamadas, tokens, custo, latência
#
# Cache: toda resposta fica em cache/respostas.jsonl (uma linha por pergunta,
# com o pedido completo e a resposta). Repetir exatamente o mesmo pedido não
# chama a API: a resposta vem do arquivo. Isso economiza crédito e deixa os
# benchmarks reproduzíveis (todos os processos recebem a mesma resposta).
#
# A chave vem da variável de ambiente TYPESAFE_API_KEY e nunca é impressa.

using HTTP, JSON3, SHA, OrderedCollections, Statistics, Printf

# Para usar outro modelo com a mesma "cara" de API (ex.: Clef da Cloudflare),
# basta criar outro `ModeloDecisao`. O Clef via Workers AI devolve a resposta
# dentro de um campo `result` e leva o modelo na URL, então vai precisar de um
# ajuste em `chama_api` quando formos testá-lo.
Base.@kwdef struct ModeloDecisao
    nome::String
    url::String
    modelo::String          # versão fixa: o alias "jev-latest" pode mudar no meio do experimento
    variavel_chave::String
    preco_por_milhao::Float64
end

const JEV = ModeloDecisao(nome="jev", url="https://api.typesafe.ai/v1/systemone",
                          modelo="jev-1.13.0", variavel_chave="TYPESAFE_API_KEY",
                          preco_por_milhao=0.042)

# Modo do cache:
#   :usar      lê do cache; se não tiver, chama a API e guarda (padrão)
#   :so_cache  só lê do cache e dá erro se faltar (garante gasto zero, p.ex. em benchmarks)
#   :renovar   sempre chama a API e guarda a resposta nova (p.ex. para medir latência)
const MODO_CACHE = Ref(:usar)

# Trava contra loops: a sessão para de chamar a API ao passar deste total de
# tokens (2 milhões ≈ US$ 0,08 no Jev). Aumente de propósito se precisar.
const LIMITE_TOKENS = Ref(2_000_000)

const ARQUIVO_CACHE = joinpath(@__DIR__, "cache", "respostas.jsonl")

# Disjuntor: quando uma pergunta esgota as tentativas, a API fica marcada como
# fora do ar por PAUSA_APOS_FALHA segundos e as próximas perguntas falham na
# hora. Sem isso, um escalonador com a API inacessível esperaria todos os
# timeouts de novo em cada task.
const TENTATIVAS = Ref(6)
const PAUSA_APOS_FALHA = Ref(300.0)
const FORA_DO_AR_ATE = Ref(0.0)

mutable struct Uso
    chamadas::Int
    acertos_cache::Int
    tokens::Int
    latencias_ms::Vector{Float64}
end
const USO = Uso(0, 0, 0, Float64[])
const TRAVA = ReentrantLock()
const CACHE = Ref{Union{Nothing,Dict{String,Any}}}(nothing)
const CHAVES = Dict{String,String}()

# ---------------------------------------------------------------- perguntas
# Construtores das três perguntas. As opções ficam na ordem em que você passar
# (OrderedDict), porque a ordem é enviada ao modelo e pode influenciar a
# resposta: a própria TypeSafe avisa que o Jev tende a preferir a 1ª opção.

noul(instrucoes; criterios=nothing) =
    criterios === nothing ?
        OrderedDict{String,Any}("type" => "noul", "instructions" => instrucoes) :
        OrderedDict{String,Any}("type" => "noul", "instructions" => instrucoes, "criteria" => criterios)

escolha(instrucoes, opcoes) =
    OrderedDict{String,Any}("type" => "choice", "instructions" => instrucoes,
                            "criteria" => OrderedDict{String,Any}(string(k) => v for (k, v) in opcoes))

nota(instrucoes, niveis::AbstractVector) =
    OrderedDict{String,Any}("type" => "score", "instructions" => instrucoes, "criteria" => collect(niveis))

# --------------------------------------------------------------------- chave

function chave_api(nome::String)
    lock(TRAVA) do
        haskey(CHAVES, nome) && return CHAVES[nome]
        valor = get(ENV, nome, "")
        if isempty(valor) && Sys.iswindows()
            # Programas abertos antes de a variável ser criada não a enxergam.
            # Lê o valor salvo na conta do Windows (sem imprimir nada).
            valor = try
                readchomp(`powershell -NoProfile -Command "[Environment]::GetEnvironmentVariable('$nome','User')"`)
            catch
                ""
            end
        end
        isempty(valor) && error("variável de ambiente $nome não encontrada")
        CHAVES[nome] = valor
        return valor
    end
end

# --------------------------------------------------------------------- cache

function cache!()
    lock(TRAVA) do
        CACHE[] === nothing || return CACHE[]
        c = Dict{String,Any}()
        if isfile(ARQUIVO_CACHE)
            for linha in eachline(ARQUIVO_CACHE)
                isempty(strip(linha)) && continue
                registro = JSON3.read(linha)
                c[String(registro.chave)] = registro.resposta
            end
        end
        CACHE[] = c
        return c
    end
end

function guarda!(chave, pedido, resposta, latencia_ms)
    registro = OrderedDict{String,Any}(
        "chave" => chave,
        "quando" => Libc.strftime("%Y-%m-%d %H:%M:%S", time()),
        "latencia_ms" => round(latencia_ms; digits=1),
        "pedido" => pedido,
        "resposta" => resposta)
    mkpath(dirname(ARQUIVO_CACHE))
    open(ARQUIVO_CACHE, "a") do io
        JSON3.write(io, registro)
        println(io)
    end
end

# ------------------------------------------------------------------ chamada

const STATUS_TEMPORARIO = (408, 429, 500, 502, 503, 504, 529)

function marca_fora_do_ar!(m::ModeloDecisao, motivo)
    FORA_DO_AR_ATE[] = time() + PAUSA_APOS_FALHA[]
    error("$(m.nome): $motivo; API marcada como fora do ar por $(round(Int, PAUSA_APOS_FALHA[])) s")
end

function chama_api(m::ModeloDecisao, corpo::String)
    if time() < FORA_DO_AR_ATE[]
        error("$(m.nome): API marcada como fora do ar (falhou há pouco); nada foi enviado")
    end
    cabecalhos = ["Authorization" => "Bearer " * chave_api(m.variavel_chave),
                  "Content-Type" => "application/json"]
    n = TENTATIVAS[]
    for tentativa in 1:n
        espera = min(2.0^(tentativa - 1), 30.0) * (0.5 + rand())  # backoff exponencial com sorteio
        resposta = try
            HTTP.post(m.url, cabecalhos, corpo;
                      status_exception=false, retry=false,
                      connect_timeout=10, request_timeout=60)
        catch e
            # Não repassa a exceção original: ela pode trazer o pedido (com a chave).
            tentativa < n || marca_fora_do_ar!(m, "falha de rede ($(nameof(typeof(e)))) depois de $n tentativas")
            @warn "$(m.nome): falha de rede ($(nameof(typeof(e)))), tentando de novo em $(round(espera; digits=1)) s"
            sleep(espera)
            continue
        end
        resposta.status == 200 && return JSON3.read(resposta.body)
        texto = String(copy(resposta.body))
        if resposta.status in STATUS_TEMPORARIO
            tentativa < n || marca_fora_do_ar!(m, "HTTP $(resposta.status) depois de $n tentativas")
            @warn "$(m.nome): HTTP $(resposta.status), tentando de novo em $(round(espera; digits=1)) s"
            sleep(espera)
            continue
        end
        resposta.status == 401 && error("$(m.nome): chave inválida ou ausente (confira $(m.variavel_chave))")
        resposta.status == 422 && error("$(m.nome): pedido inválido (HTTP 422): $texto")
        error("$(m.nome): HTTP $(resposta.status): $texto")
    end
end

"""
    pergunta(m, state, perguntas) -> JSON3.Object

Manda `state` e `perguntas` (Dict id => pergunta) ao modelo `m` e devolve a
resposta (`r.answers.<id>`, `r.usage`, `r.model`). Usa o cache conforme
`MODO_CACHE[]`.
"""
function pergunta(m::ModeloDecisao, state, perguntas)
    pedido = OrderedDict{String,Any}("model" => m.modelo, "state" => state, "questions" => perguntas)
    corpo = JSON3.write(pedido)
    # A chave do cache é o pedido exatamente como vai para o modelo, então
    # mudar a ordem das opções conta como outro pedido (e pode ter outra resposta).
    chave = bytes2hex(sha256(corpo))
    cache = cache!()
    if MODO_CACHE[] !== :renovar
        guardada = lock(() -> get(cache, chave, nothing), TRAVA)
        if guardada !== nothing
            lock(() -> (USO.acertos_cache += 1), TRAVA)
            return guardada
        end
        MODO_CACHE[] === :so_cache &&
            error("pergunta fora do cache com MODO_CACHE[] = :so_cache (nada foi enviado à API)")
    end
    lock(TRAVA) do
        USO.tokens >= LIMITE_TOKENS[] &&
            error("limite de $(LIMITE_TOKENS[]) tokens atingido nesta sessão; aumente LIMITE_TOKENS[] se for de propósito")
    end
    t0 = time_ns()
    resposta = chama_api(m, corpo)
    latencia_ms = (time_ns() - t0) / 1e6
    lock(TRAVA) do
        USO.chamadas += 1
        USO.tokens += Int(get(get(resposta, :usage, Dict()), :input_tokens, 0))
        push!(USO.latencias_ms, latencia_ms)
        cache[chave] = resposta
        guarda!(chave, pedido, resposta, latencia_ms)
    end
    return resposta
end

function resumo_uso(m::ModeloDecisao=JEV)
    lock(TRAVA) do
        @printf("chamadas a API: %d | respostas do cache: %d | tokens: %d | custo estimado: US\$ %.5f\n",
                USO.chamadas, USO.acertos_cache, USO.tokens, USO.tokens * m.preco_por_milhao / 1e6)
        if !isempty(USO.latencias_ms)
            l = USO.latencias_ms
            @printf("latencia por chamada: mediana %.0f ms | min %.0f ms | max %.0f ms\n",
                    median(l), minimum(l), maximum(l))
        end
    end
end
