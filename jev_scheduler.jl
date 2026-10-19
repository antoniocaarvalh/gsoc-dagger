# JevScheduler: um escalonador JIT do Datadeps que pergunta ao Jev em qual
# processo cada task deve rodar.
#
# Uso (depois de `using Dagger`, só no processo principal):
#     include("jev_scheduler.jl")
#     s = JevScheduler()
#     Dagger.spawn_datadeps(; scheduler=s) do ... end
#     relatorio(s)
#
# Divisão do trabalho:
#   - o Jev escolhe o PROCESSO, lendo onde moram os dados da task;
#   - o código escolhe a THREAD dentro do processo (rodízio), respeita o escopo
#     da task e rastreia para onde foram os blocos escritos fora de casa.
#
# A pergunta descreve só o *padrão* (função, tipo de acesso, tamanho e
# processo de cada argumento), sem o nome dos blocos. Assim tasks com o mesmo
# padrão viram a mesma pergunta e saem do cache de jev.jl: as 512 tasks de um
# matmul 8x8 viram 8 perguntas.
include("jev.jl")

const INSTRUCOES_ESCALONADOR =
    "Choose the process that should run this task so that the fewest tile copies happen " *
    "between processes. Every tile the task uses that is not already stored on the chosen process " *
    "must be copied to it first. A tile that the task writes and that is stored on another process " *
    "costs two copies: one to bring it in and one to send it back home afterwards. Copying a tile is slow."

# Variante com a regra de desempate. Em empates, levar o bloco escrito para
# outro processo não custa mais *nesta* task, mas as próximas tasks que usam
# esse bloco passam a precisar de cópias (no Cholesky o mesmo bloco é
# atualizado várias vezes). Foi daí que vieram as cópias a mais do Jev.
const INSTRUCOES_DESEMPATE = INSTRUCOES_ESCALONADOR *
    " If several processes need the same number of copies, choose the one that already stores " *
    "the tile the task writes, so that tile stays home."

mutable struct JevScheduler <: Dagger.DataDepsScheduler
    # Quem responde: `(state, perguntas) -> resposta`. Por padrão, o Jev; nos
    # testes e como controle, o `oraculo_localidade` abaixo.
    perguntar::Function
    instrucoes::String
    # Abaixo desta confiança, a decisão vai para o RoundRobin (0.0 = sempre segue a resposta).
    limiar::Float64
    reserva::Dagger.RoundRobinScheduler
    # Rodízio de threads dentro de cada processo.
    proxima_thread::Dict{Int,Int}
    # Onde está a versão mais nova de cada bloco que já foi escrito fora de casa.
    mora_em::IdDict{Any,Int}
    trava::ReentrantLock
    # Estatísticas desta instância.
    tarefas::Int
    pelo_modelo::Int
    pela_reserva::Int
    falhas::Int        # perguntas sem resposta (rede, limite...): foram para a reserva
    por_processo::Dict{Int,Int}
    decisoes::Dict{String,Tuple{Int,Float64}}  # padrão => (processo, confiança)
end

JevScheduler(; modelo=JEV, perguntar=(state, perguntas) -> pergunta(modelo, state, perguntas),
             instrucoes=INSTRUCOES_ESCALONADOR, limiar=0.0) =
    JevScheduler(perguntar, instrucoes, limiar, Dagger.RoundRobinScheduler(), Dict{Int,Int}(), IdDict{Any,Int}(),
                 ReentrantLock(), 0, 0, 0, 0, Dict{Int,Int}(), Dict{String,Tuple{Int,Float64}}())

# O modo hierárquico clona o escalonador por partição.
Base.similar(s::JevScheduler) = JevScheduler(; perguntar=s.perguntar, instrucoes=s.instrucoes, limiar=s.limiar)

# Controle: recebe exatamente a mesma descrição que o Jev e responde com a
# conta certa (menos cópias; um bloco escrito fora de casa custa 2; empate vai
# para quem guarda o bloco escrito). Mostra o melhor que o Jev poderia fazer
# com essa informação, e testa a mecânica do escalonador sem rede.
function oraculo_localidade(state, perguntas)
    procs = [parse(Int, last(split(o, "_"))) for o in keys(perguntas["processo"]["criteria"])]
    lugar(a) = startswith(a["stored_on"], "process ") ? parse(Int, a["stored_on"][9:end]) : nothing
    function copias(p)
        n = 0
        for a in state["arguments"]
            l = lugar(a)
            (l === nothing || l == p) && continue
            n += a["access"] == "read only" ? 1 : 2
        end
        return n
    end
    menor = minimum(copias, procs)
    candidatos = [p for p in procs if copias(p) == menor]
    escritos = [lugar(a) for a in state["arguments"] if a["access"] != "read only" && lugar(a) !== nothing]
    i = findfirst(in(candidatos), escritos)
    escolhido = i === nothing ? first(candidatos) : escritos[i]
    return (answers=(processo=(choice="process_$escolhido", confidence=1.0),),)
end

processo_de(p::Dagger.Processor) = Dagger.root_worker_id(only(Dagger.memory_spaces(p)))

function texto_tamanho(bytes)
    bytes >= 2^20 && return "$(round(bytes / 2^20; digits=1)) MB"
    bytes >= 2^10 && return "$(round(bytes / 2^10; digits=1)) KB"
    return "$bytes bytes"
end

nome_funcao(f) = f isa Function ? string(nameof(f)) :
                 f isa Dagger.Chunk ? replace(string(Dagger.chunktype(f)), r"^typeof\((.*)\)$" => s"\1") :
                 string(typeof(f))

# Para cada argumento com dados: (objeto que identifica o bloco, acesso, bytes, processo onde mora).
# Tasks ainda não terminadas (de dentro da mesma região) não são esperadas: o
# lugar delas fica "desconhecido", porque esperar aqui travaria o Datadeps.
function argumentos_com_dados(s::JevScheduler, spec)
    args = Tuple{Any,String,Int,Union{Int,Nothing}}[]
    for arg in spec.fargs[2:end]
        x, deps = Dagger.unwrap_inout(Dagger.value(arg))
        x isa Union{Dagger.DTask,Dagger.Chunk} || continue
        le = any(d -> d[2], deps)
        escreve = any(d -> d[3], deps)
        acesso = le && escreve ? "read and write" : escreve ? "write only" : "read only"
        if x isa Dagger.DTask
            isready(x) || (push!(args, (x, acesso, 0, nothing)); continue)
            x = fetch(x; raw=true)
        end
        x isa Dagger.Chunk || continue
        bytes = hasproperty(x.handle, :size) ? Int(x.handle.size) : 0
        casa = Dagger.root_worker_id(Dagger.memory_space(x))
        push!(args, (x, acesso, bytes, get(s.mora_em, x, casa)))
    end
    return args
end

function Dagger.datadeps_schedule_task(s::JevScheduler, state, all_procs, all_scope, task_scope, spec, task)
    compativeis = filter(p -> Dagger.proc_in_scope(p, task_scope), all_procs)
    isempty(compativeis) && throw(Dagger.Sch.SchedulingException("nenhum processador compativel com o escopo $task_scope"))
    processos = sort!(unique(processo_de.(compativeis)))
    args = argumentos_com_dados(s, spec)

    escolhido, confianca = nothing, 0.0
    if !isempty(args) && length(processos) > 1
        state_jev = OrderedDict(
            "task" => "call to the function `$(nome_funcao(Dagger.value(spec.fargs[1])))`",
            "arguments" => [OrderedDict("access" => acesso, "size" => texto_tamanho(bytes),
                                        "stored_on" => p === nothing ? "unknown (still being computed)" : "process $p")
                            for (_, acesso, bytes, p) in args],
            "processes" => "$(length(processos)) processes ($(join(processos, ", "))) with separate memory")
        opcoes = OrderedDict("process_$p" => (p == 1 ? "Process 1 (the main process)" : "Process $p") for p in processos)
        try
            r = s.perguntar(state_jev, OrderedDict("processo" => escolha(s.instrucoes, opcoes)))
            a = r.answers.processo
            escolhido = parse(Int, last(split(String(a.choice), "_")))
            confianca = Float64(a.confidence)
            lock(s.trava) do
                s.decisoes[JSON3.write(state_jev)] = (escolhido, confianca)
            end
        catch e
            # Sem resposta (rede, limite de tokens, :so_cache...): usa a reserva e conta a falha.
            lock(() -> (s.falhas += 1), s.trava)
            s.falhas == 1 && @warn "JevScheduler: sem resposta do modelo, usando RoundRobin" motivo=(e isa ErrorException ? e.msg : nameof(typeof(e)))
            escolhido = nothing
        end
    end

    lock(s.trava) do
        s.tarefas += 1
        if escolhido === nothing || confianca < s.limiar || !(escolhido in processos)
            s.pela_reserva += 1
            proc = Dagger.datadeps_schedule_task(s.reserva, state, compativeis, all_scope, task_scope, spec, task)
        else
            s.pelo_modelo += 1
            threads = filter(p -> processo_de(p) == escolhido, compativeis)
            i = get(s.proxima_thread, escolhido, 1)
            proc = threads[mod1(i, length(threads))]
            s.proxima_thread[escolhido] = i + 1
        end
        w = processo_de(proc)
        s.por_processo[w] = get(s.por_processo, w, 0) + 1
        # Um bloco escrito por esta task passa a ter a versão mais nova onde ela roda.
        for (bloco, acesso, _, _) in args
            acesso != "read only" && bloco isa Dagger.Chunk && (s.mora_em[bloco] = w)
        end
        return proc
    end
end

function relatorio(s::JevScheduler)
    lock(s.trava) do
        println("tarefas: $(s.tarefas) | decididas pelo modelo: $(s.pelo_modelo) | pela reserva (RoundRobin): ",
                "$(s.pela_reserva) (das quais $(s.falhas) por falta de resposta)")
        println("tarefas por processo: ", sort(collect(s.por_processo)))
        println("padroes distintos perguntados: $(length(s.decisoes))")
        confs = [c for (_, c) in values(s.decisoes)]
        isempty(confs) || @printf("confianca nos padroes: min %.2f | mediana %.2f\n", minimum(confs), median(confs))
    end
end
