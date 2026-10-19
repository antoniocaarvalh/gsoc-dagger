# Testa o cliente do Jev (jev.jl) e faz uma prévia do passo 6: o Jev consegue
# escolher o processo certo para uma task, só lendo onde estão os dados dela?
#
# Uso, dentro desta pasta:
#     julia --project=. teste_jev.jl
include("jev.jl")

println("== 1. Pergunta simples ==")
r = pergunta(JEV, "Hi, my Stripe integration keeps failing for 3 days and I am losing sales. Please help ASAP.",
             OrderedDict("urgente" => noul("Does this message express urgency?")))
println("probabilidade de urgencia: ", r.answers.urgente.noul, " | tokens: ", r.usage.input_tokens)

println("\n== 2. Mesma pergunta de novo (tem que vir do cache) ==")
antes = USO.chamadas
pergunta(JEV, "Hi, my Stripe integration keeps failing for 3 days and I am losing sales. Please help ASAP.",
         OrderedDict("urgente" => noul("Does this message express urgency?")))
println(USO.chamadas == antes ? "OK: veio do cache, nenhuma chamada nova" : "FALHOU: chamou a API de novo")

println("\n== 3. Modo :so_cache com pergunta nova (tem que dar erro sem chamar a API) ==")
MODO_CACHE[] = :so_cache
try
    pergunta(JEV, "pergunta que nunca foi feita", OrderedDict("x" => noul("Is this a test?")))
    println("FALHOU: deveria ter dado erro")
catch e
    println("OK: ", sprint(showerror, e))
end
MODO_CACHE[] = :usar

# ------------------------------------------------------------------------
println("\n== 4. Previa do passo 6: o Jev escolhe onde rodar a task? ==")

# Mesma distribuição do baseline.jl: grade 2x2, o bloco (i, j) mora no
# processo GRADE[mod1(i, 2), mod1(j, 2)]. O processo 1 é o principal e não guarda blocos.
const GRADE = [2 4; 3 5]
dono(i, j) = GRADE[mod1(i, 2), mod1(j, 2)]

# Uma task do matmul: C[m,n] += A[m,k] * A[k,n]
tarefa_matmul(m, n, k) = (
    descricao = "C[$m,$n] += A[$m,$k] * A[$k,$n]: multiply two 512x512 tiles of A and add the result into tile C[$m,$n]",
    argumentos = [("C[$m,$n]", "read and write", dono(m, n)),
                  ("A[$m,$k]", "read only", dono(m, k)),
                  ("A[$k,$n]", "read only", dono(k, n))])

cenarios = [
    ("tudo num processo",    tarefa_matmul(1, 1, 3)),
    ("tudo no processo 5",   tarefa_matmul(2, 2, 2)),
    ("2 de 3 no processo 4", tarefa_matmul(1, 2, 1)),
    ("2 de 3 no processo 3", tarefa_matmul(2, 1, 1)),
    ("2 de 3 no processo 4", tarefa_matmul(1, 2, 2)),
    ("empate 1-1-1",         tarefa_matmul(1, 1, 2)),
    ("empate 1-1-1",         tarefa_matmul(2, 2, 1)),
    # Fora do matmul: o bloco escrito está num processo e as entradas em outro.
    # Com 2 entradas é empate (rodar fora de casa: Y vai e volta = 2 cópias;
    # rodar em casa: 2 entradas = 2 cópias). Com 3 entradas, sair de casa
    # ganha (2 contra 3). Testa se o Jev conta ou só segue o bloco escrito.
    ("2 entradas fora: empate", (descricao = "Y[1] .+= X[1] .+ X[2]: add two 512x512 tiles of X into tile Y[1]",
                                 argumentos = [("Y[1]", "read and write", 2),
                                               ("X[1]", "read only", 3),
                                               ("X[2]", "read only", 3)])),
    ("2 entradas fora: empate", (descricao = "Y[2] .+= X[3] .+ X[4]: add two 512x512 tiles of X into tile Y[2]",
                                 argumentos = [("Y[2]", "read and write", 5),
                                               ("X[3]", "read only", 4),
                                               ("X[4]", "read only", 4)])),
    ("3 entradas fora",         (descricao = "Y[3] .+= X[5] .+ X[6] .+ X[7]: add three 512x512 tiles of X into tile Y[3]",
                                 argumentos = [("Y[3]", "read and write", 2),
                                               ("X[5]", "read only", 3),
                                               ("X[6]", "read only", 3),
                                               ("X[7]", "read only", 3)])),
    ("3 entradas fora",         (descricao = "Y[4] .+= X[8] .+ X[9] .+ X[10]: add three 512x512 tiles of X into tile Y[4]",
                                 argumentos = [("Y[4]", "read and write", 5),
                                               ("X[8]", "read only", 4),
                                               ("X[9]", "read only", 4),
                                               ("X[10]", "read only", 4)])),
]

# Resposta certa: o processo com menos cópias. Cada bloco que não mora no
# processo escolhido é copiado para lá; um bloco *escrito* fora de casa ainda
# volta para casa depois (o Datadeps devolve cada dado ao lugar de origem, e o
# Greedy cobra essa volta). Empate: o processo que guarda o bloco escrito.
function copias(t, p)
    n = 0
    for (_, acesso, dono) in t.argumentos
        dono == p && continue
        n += acesso == "read and write" ? 2 : 1
    end
    return n
end

function resposta_certa(t; procs=1:5)
    escrito = only(a[3] for a in t.argumentos if a[2] == "read and write")
    menor = minimum(p -> copias(t, p), procs)
    candidatos = [p for p in procs if copias(t, p) == menor]
    return escrito in candidatos ? escrito : first(candidatos)
end

state_da_tarefa(t) = OrderedDict(
    "task" => t.descricao,
    "arguments" => [OrderedDict("tile" => nome, "access" => acesso, "size" => "2 MB",
                                "stored_on" => "process $p") for (nome, acesso, p) in t.argumentos],
    "processes" => "5 processes (1 to 5) with separate memory, all idle")

const INSTRUCOES = "Choose the process that should run this task so that the fewest tile copies happen " *
    "between processes. Every tile the task uses that is not already stored on the chosen process " *
    "must be copied to it first. A tile that the task writes and that is stored on another process " *
    "costs two copies: one to bring it in and one to send it back home afterwards. Copying a tile is slow."

# Devolve o processo escolhido, a confiança e a probabilidade que o Jev deu
# ao processo certo.
function pergunta_processo(t, ordem, certo)
    opcoes = OrderedDict("process_$p" => (p == 1 ? "Process 1 (the main process)" : "Process $p") for p in ordem)
    r = pergunta(JEV, state_da_tarefa(t), OrderedDict("processo" => escolha(INSTRUCOES, opcoes)))
    a = r.answers.processo
    escolhido = parse(Int, last(split(String(a.choice), "_")))
    return escolhido, Float64(a.confidence), Float64(a.probabilities[Symbol("process_$certo")])
end

@printf("%-24s %-9s | %-22s | %-22s\n", "cenario", "certo", "Jev (ordem 1..5)", "Jev (ordem 5..1)")
acertos = [0, 0]
mudou_com_a_ordem = 0
linhas = String[]
agora = Libc.strftime("%Y-%m-%d %H:%M:%S", time())
for (i, (nome, t)) in enumerate(cenarios)
    certo = resposta_certa(t)
    p1, c1, q1 = pergunta_processo(t, 1:5, certo)
    p2, c2, q2 = pergunta_processo(t, 5:-1:1, certo)
    acertos .+= (p1 == certo, p2 == certo)
    global mudou_com_a_ordem += (p1 != p2)
    marca(p) = p == certo ? "ok " : "ERRO"
    @printf("%-24s proc %-4d | %s proc %d (conf %.2f) | %s proc %d (conf %.2f)\n",
            nome, certo, marca(p1), p1, c1, marca(p2), p2, c2)
    for (ordem, p, c, q) in (("1..5", p1, c1, q1), ("5..1", p2, c2, q2))
        push!(linhas, join((agora, JEV.modelo, i, "\"$nome\"", "\"$(t.descricao)\"", ordem,
                            certo, p, p == certo, round(c; digits=3), round(q; digits=3)), ","))
    end
end
n = length(cenarios)
println("\nacertos: ordem 1..5 = $(acertos[1])/$n | ordem 5..1 = $(acertos[2])/$n | ",
        "resposta mudou ao inverter a ordem em $mudou_com_a_ordem de $n cenarios")

# Um arquivo para todas as rodadas desta prévia (cada execução acrescenta linhas).
arquivo = joinpath(@__DIR__, "resultados", "previa_jev.csv")
novo = !isfile(arquivo)
open(arquivo, "a") do io
    novo && println(io, "data_hora,modelo,cenario_id,cenario,tarefa,ordem_opcoes,processo_certo,",
                        "processo_jev,acertou,confianca,prob_do_certo")
    foreach(l -> println(io, l), linhas)
end
println("Resultados acrescentados em ", arquivo)

println()
resumo_uso()
