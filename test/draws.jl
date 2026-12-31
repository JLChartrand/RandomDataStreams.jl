# The draw suites of the package's own generators, for the TestU01 harness.
#
# A draw suite hands a battery value i of streams 1, 2, 3, ... in creation
# order: the points that vary the stream at a fixed position, L'Ecuyer et al.'s
# (2021, Sec. 5) Psi_{K,i}. Every value comes from a fresh stream, so a defect
# confined to the first values of each stream fills the whole sequence, where
# the interleaved suite, which keeps its streams throughout, sees it only in its
# first values. Julia's task streams have theirs in taskrng.jl.
#
#   StreamDraws(gen, i)              value i of each stream `gen` makes, in
#                                    order: one `next_stream!` per value
#   StreamDrawsGen(make, seeded, i)  next_stream! returns the draws of root
#                                    0, 1, 2, ...: root 0 is make(), the stream
#                                    generator of every other suite, so that
#                                    value k of root 0 is value i of the k-th
#                                    stream they use; root r >= 1 is seeded(r),
#                                    the family's stream generator seeded with
#                                    the integer r
#
# The roots are what `--skip` moves through, as the root seeds of Julia's task
# streams are: a replay at `--skip=1024` draws from root 1024. Roots other than
# 0 start where splitmix64 puts the integer r, not past an end of root 0, so
# they are disjoint from it in probability rather than by construction: a
# BigCrush run takes about 2^38 values, and the worst case is the 64-bit key
# of Philox4x32-10, two runs of 2^38 consecutive keys meeting with probability
# about 2^-25.
#
# Values are `rand(Float64)`, what TestU01 is given in every suite of uniforms:
# for the generators with 32-bit words a double takes two words, so draw 2 of
# Philox4x32-10 is words 3 and 4 of the first block of each key.

using Random
import RandomDataStreams: next_stream!

struct StreamDraws{G} <: AbstractRNG
    gen::G
    i::Int
end

@inline function Random.rand(d::StreamDraws, ::Type{Float64})
    r = next_stream!(d.gen)
    for _ in 1:d.i-1
        rand(r, Float64)
    end
    return rand(r, Float64)
end

mutable struct StreamDrawsGen{F,S}
    make::F
    seeded::S
    i::Int
    root::Int
end

StreamDrawsGen(make, seeded, i::Int) =
    i >= 1 ? StreamDrawsGen(make, seeded, i, 0) : throw(ArgumentError("draw $i: from 1"))

function next_stream!(g::StreamDrawsGen)
    gen = g.root == 0 ? g.make() : g.seeded(g.root)
    g.root += 1
    return StreamDraws(gen, g.i)
end
