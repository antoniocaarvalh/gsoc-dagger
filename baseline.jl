# Benchmark dos escalonadores do Datadeps: os do Dagger, o JevScheduler e o
# oráculo (controle).
#
# Uso, dentro desta pasta:
#     julia --project=. -t 2 baseline.jl [N] [B] [hierarquico] [escalonadores] [cargas]
# N = tamanho da matriz (padrão 4096), B = tamanho de cada bloco (padrão 512),
# hierarquico = true/false (padrão true), escalonadores e cargas = listas
# separadas por vírgulas (padrão: todos). A variável de ambiente AMOSTRAS
# muda o número de medições (padrão 5).
# Ex.: baseline.jl 4096 512 false RoundRobin,Greedy,Oraculo cholesky
using Distributed

# Processos separados têm cada um a sua memória: pôr uma task longe dos dados
# dela custa uma cópia, e é aí que a escolha do escalonador faz diferença.
const NWORKERS = 4
const NTHREADS = 2   # threads por processo
addprocs(NWORKERS; exeflags=`--project=$(Base.active_project()) -t $NTHREADS`)

@everywhere begin
    using Dagger, LinearAlgebra
    # Uma thread de BLAS por task: quem paraleliza é o Dagger. Sem isso cada
    # processo abre várias threads de BLAS e elas disputam a CPU, o que vira ruído.
    BLAS.set_num_threads(1)
end
using Statistics, Printf
import Base.ScopedValues: with
# O escalonador só roda no processo principal, então só ele carrega o código do Jev.
include(joinpath(@__DIR__, "jev_scheduler.jl"))

# Igual a benchmark/worker.jl: o contexto enxerga o processo principal e os workers.
Dagger.Sch.EAGER_CONTEXT[] = Context()

const N = length(ARGS) >= 1 ? parse(Int, ARGS[1]) : 4096
const B = length(ARGS) >= 2 ? parse(Int, ARGS[2]) : 512
# Modo hierárquico (padrão do Dagger): as tasks são divididas por processo dono
# dos dados e o escalonador só escolhe entre as threads daquele processo.
# Com `false` (modo plano), o escalonador escolhe entre todos os processos.
const HIER = length(ARGS) >= 3 ? parse(Bool, ARGS[3]) : true
# O primeiro plano dos escalonadores AOT é feito sem medições (lição 58 do
# AGENTS.md), então aquecemos antes de medir para não prejudicá-los.
const AQUECIMENTO = 3
# Medições por escalonador (mude com a variável de ambiente AMOSTRAS).
const AMOSTRAS = parse(Int, get(ENV, "AMOSTRAS", "5"))

# Uma instância nova por execução, como o Dagger faz quando ninguém escolhe
# (o RoundRobin guarda estado e continuaria o rodízio da execução anterior).
const TODOS_ESCALONADORES = [
    "RoundRobin" => () -> Dagger.RoundRobinScheduler(),
    "Greedy"     => () -> Dagger.GreedyScheduler(),
    # Controle: mesma descrição que o Jev recebe, respondida pela conta exata.
    "Oraculo"    => () -> JevScheduler(perguntar=oraculo_localidade),
    "Jev"        => () -> JevScheduler(),
    # Jev com a regra de desempate nas instruções (manter o bloco escrito em casa).
    "JevDesempate" => () -> JevScheduler(instrucoes=INSTRUCOES_DESEMPATE),
    # Jev, mas com confiança abaixo de 0.85 a decisão vai para o RoundRobin.
    "JevLimiar"  => () -> JevScheduler(limiar=0.85),
]
const ESCOLHIDOS = length(ARGS) >= 4 ? split(ARGS[4], ",") : first.(TODOS_ESCALONADORES)
const ESCALONADORES = filter(e -> first(e) in ESCOLHIDOS, TODOS_ESCALONADORES)

# Onde cada bloco começa: grade 2x2 de workers (block-cyclic, como no ScaLAPACK).
# O bloco (i, j) fica no worker GRADE[mod1(i, 2), mod1(j, 2)], então os 4
# workers recebem a mesma quantidade de blocos e todos os escalonadores partem
# da mesma distribuição. (`:cyclicrow` reparte as linhas entre *threads*: com 4
# linhas de blocos e 10 threads, só os processos 1 e 2 recebiam dados.)
#
# A variável de ambiente DISTRIBUICAO muda isso:
#   grade        grade 2x2 com os 4 workers (padrão)
#   concentrada  todos os blocos no primeiro worker
#   metade       blocos só em 2 dos 4 workers
const DISTRIBUICAO = get(ENV, "DISTRIBUICAO", "grade")
const GRADE = DISTRIBUICAO == "grade"       ? reshape(workers(), 2, 2) :
              DISTRIBUICAO == "concentrada" ? fill(first(workers()), 2, 2) :
              DISTRIBUICAO == "metade"      ? [workers()[1] workers()[2]; workers()[1] workers()[2]] :
              error("DISTRIBUICAO desconhecida: $DISTRIBUICAO (use grade, concentrada ou metade)")

function blocos_aleatorios()
    A = rand(Blocks(B, B), Float64, N, N; assignment=GRADE)
    wait(A)
    return A
end

function vazia()
    C = DArray{Float64}(undef, Blocks(B, B), N, N; assignment=GRADE)
    wait(C)
    return C
end

# Matriz simétrica positiva definida para o Cholesky (igual a `_spd` em
# benchmark/suites/linalg.jl).
function spd()
    G = blocos_aleatorios()
    A = vazia()
    mul!(A, G, G')
    wait(A)
    return A
end

# A saída do matmul também é alocada antes, na mesma grade (`A * A` deixaria o
# Dagger escolher onde criar o resultado).
const TODAS_CARGAS = [
    "matmul"   => (prepara=() -> (blocos_aleatorios(), vazia()),
                   roda=((A, C),) -> (mul!(C, A, A); wait(C))),
    "cholesky" => (prepara=() -> (spd(),),
                   roda=((A,),) -> wait(cholesky(A).factors)),
]
# 5º argumento opcional: quais cargas rodar (padrão: todas). Ex.: cholesky
const CARGAS = length(ARGS) >= 5 ? filter(c -> first(c) in split(ARGS[5], ","), TODAS_CARGAS) : TODAS_CARGAS

# Roda `f` com os logs ligados e conta as cópias de dados entre memórias, do
# mesmo jeito que test/datadeps.jl faz. Os logs deixam tudo mais lento, por
# isso essa rodada fica separada das que medem tempo.
function conta_copias(f)
    Dagger.enable_logging!(; tasknames=true, all_task_deps=false)
    logs = try
        f()
        Dagger.fetch_logs!()
    finally
        Dagger.disable_logging!()
    end
    n = 0
    for w in keys(logs), ev in logs[w][:core]
        ev.category == :datadeps_copy && ev.kind == :finish && (n += 1)
    end
    return n
end

const CABECALHO = "data_hora,carga,escalonador,modo,N,B,workers,threads,mediana_s,melhor_s,copias,primeira_s,chamadas_api,distribuicao"

function main()
    modo = HIER ? "hierarquico" : "plano"
    println("N = $N, bloco = $B ($(N ÷ B)x$(N ÷ B) blocos), ",
            "$(nprocs()) processos x $NTHREADS threads, modo $modo, distribuicao $DISTRIBUICAO")
    println("escalonadores: ", join(first.(ESCALONADORES), ", "))
    donos = [c.handle.owner for c in fetch.(blocos_aleatorios().chunks; raw=true)]
    println("dono de cada bloco no inicio: ", donos)
    linhas = String[]
    agora = Libc.strftime("%Y-%m-%d %H:%M:%S", time())
    for (carga, c) in CARGAS
        dados = c.prepara()
        # Aquecimento geral (compilação), para não cair na conta de quem roda primeiro.
        for _ in 1:2
            with(() -> c.roda(dados), Dagger.DATADEPS_SCHEDULER => Dagger.RoundRobinScheduler(),
                 Dagger.DATADEPS_HIERARCHICAL => HIER)
        end
        for (nome, faz_escalonador) in ESCALONADORES
            criados = Any[]
            function executa()
                s = faz_escalonador()
                push!(criados, s)
                with(() -> c.roda(dados), Dagger.DATADEPS_SCHEDULER => s, Dagger.DATADEPS_HIERARCHICAL => HIER)
            end
            chamadas_antes = USO.chamadas
            # A 1ª execução com cada escalonador é medida à parte: nela entram as
            # chamadas ao Jev ainda fora do cache e o 1º plano "às cegas" do Greedy.
            primeira = @elapsed executa()
            foreach(_ -> executa(), 2:AQUECIMENTO)
            tempos = map(1:AMOSTRAS) do _
                @everywhere GC.gc()
                @elapsed executa()
            end
            copias = conta_copias(executa)
            chamadas = USO.chamadas - chamadas_antes
            # Se alguma decisão não veio do modelo (rede fora, limite...), essas
            # rodadas foram RoundRobin disfarçado: não grava.
            falhas = sum(s -> s isa JevScheduler ? s.falhas : 0, criados; init=0)
            if falhas > 0
                println("$carga $nome: $falhas decisoes ficaram sem resposta do modelo; resultado NAO gravado")
                continue
            end
            @printf("%-9s %-11s mediana %7.3f s | melhor %7.3f s | %5d copias | 1a vez %7.3f s | %d chamadas ao Jev\n",
                    carga, nome, median(tempos), minimum(tempos), copias, primeira, chamadas)
            ultimo = last(criados)
            ultimo isa JevScheduler && relatorio(ultimo)
            push!(linhas, join((agora, carga, nome, modo, N, B, NWORKERS, NTHREADS,
                                median(tempos), minimum(tempos), copias, primeira, chamadas, DISTRIBUICAO), ","))
        end
    end

    # Todas as rodadas vão para o mesmo arquivo: cada execução acrescenta linhas.
    pasta = joinpath(@__DIR__, "resultados")
    mkpath(pasta)
    arquivo = joinpath(pasta, "resultados.csv")
    novo = !isfile(arquivo)
    open(arquivo, "a") do io
        novo && println(io, CABECALHO)
        foreach(l -> println(io, l), linhas)
    end
    println("Resultados acrescentados em ", arquivo)
    resumo_uso()
end

main()
