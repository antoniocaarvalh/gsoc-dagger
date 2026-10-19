# Monta o ambiente do experimento.
# Usa o Dagger da pasta Dagger.jl ao lado desta (ou a indicada em DAGGER_PATH), ou seja,
# a branch que estiver ativa lá.
# Para recriar o ambiente: julia setup.jl
using Pkg
Pkg.activate(@__DIR__)

const DAGGER = get(ENV, "DAGGER_PATH", normpath(joinpath(@__DIR__, "..", "Dagger.jl")))
Pkg.develop([PackageSpec(path=DAGGER),
             PackageSpec(path=joinpath(DAGGER, "lib", "TimespanLogging"))])
Pkg.add(["HTTP", "JSON3", "BenchmarkTools", "Distributed", "LinearAlgebra",
         "SHA", "OrderedCollections", "Random", "Statistics"])
Pkg.precompile()
