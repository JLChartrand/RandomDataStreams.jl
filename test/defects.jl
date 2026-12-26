# The two defects of the package's own development, rebuilt -------------------
#
# SmallCrush caught both in the package's unit tests, in August 2026, before
# the protocol the package is validated under was fixed. Neither is in the
# package any more. They are rebuilt here so that the TestU01 harness can run
# them under that protocol as positive controls: known defects, submitted like
# any generator, with their outcome predicted beforehand. Like XORWOW
# (xorwow.jl), they are something the package is validated with, not something
# it ships, and runtests.jl checks them against what they were.
#
# `MRG32k3aMantissa` is MRG32k3a with the UInt64 path that commit 2fb68e1
# removed: the mantissas of two draws in [1, 2), combined by shift and
# exclusive or. A mantissa holds 52 bits, but one MRG32k3a step supplies
# log2(m1) < 32 of them, so its low 20 bits are, up to rounding, a function of
# its high 32. Shifted and xored into the word, they leave bit 12 set in two
# words out of three. The package's UInt32 never took that path; the 32-bit
# stream that failed was the 64-bit words in halves, low half first, which is
# how test_bits.jl takes every UInt64 path, and how RNGTest took the output of
# `rand!`. That is the stream here.
#
# `PCGPow2` is PCG64 or PCG64DXSM with streams 2^96 steps apart and substreams
# 2^64, the layout of xoroshiro128, where the package jumps 2^32 (2^64 + 1) + 1
# and 2^64 + 1 (src/pcg/pcg.jl). Both multipliers are 5 modulo 8, so a jump of
# 2^m steps multiplies the state by 1 + 2^(m+2) u, u odd, and adds 2^m times an
# odd number, modulo 2^128. For m >= 62 the square of 2^(m+2) vanishes modulo
# 2^128, and the starts of successive jumps form an arithmetic progression
# whose difference is 2^m times an odd number. With m = 96, all streams agree
# in the low 96 bits of their state, at their start and after any number of
# steps; substreams, with m = 64, in the low 64. The step, the outputs and the
# seeding are the package's own, so stream 1 is the package's stream 1.

using Random
import RandomDataStreams: next_stream!, next_substream!

# MRG32k3a with the UInt64 path removed by 2fb68e1 ------------------------------

"""
    MRG32k3aMantissa(rng::MRG32k3a)

`rng` with the UInt64 path the package had until commit 2fb68e1.
`rand(r, UInt64)` is that path's word, and `rand(r, UInt32)` hands out the
words in halves, low half first. `rand(r, Float64)` is that 32-bit stream
times 2^-32, so that a battery of uniforms, which reads the high 30 bits of
each, sees the halves too; MRG32k3a's own uniforms never took that path.
`rand(r, UInt64)` ignores a high half not yet handed out.
"""
mutable struct MRG32k3aMantissa <: AbstractRNG
    rng::MRG32k3a
    high::UInt32          # the high half of the last word
    pending::Bool         # whether `high` is still to be handed out
end
MRG32k3aMantissa(rng::MRG32k3a) = MRG32k3aMantissa(rng, 0x00000000, false)

# Word for word the method of 2fb68e1^:src/mrg32k3a/typegenerator.jl, but for
# the receiver. The left operand is evaluated first, so the first draw is the
# one shifted left.
@inline Random.rand(r::MRG32k3aMantissa, ::Type{UInt64}) =
    (reinterpret(UInt64, rand(r.rng, Random.CloseOpen12_64())) << 12) ⊻
    (reinterpret(UInt64, rand(r.rng, Random.CloseOpen12_64())) >>> 40)

@inline function Random.rand(r::MRG32k3aMantissa, ::Type{UInt32})
    if r.pending
        r.pending = false
        return r.high
    end
    w = rand(r, UInt64)
    r.high = (w >>> 32) % UInt32
    r.pending = true
    return w % UInt32
end

@inline Random.rand(r::MRG32k3aMantissa, ::Type{Float64}) = rand(r, UInt32) * 0x1p-32

function next_substream!(r::MRG32k3aMantissa)
    next_substream!(r.rng)
    r.pending = false
    return r
end

"The package's MRG32k3a streams, each with the UInt64 path removed by 2fb68e1."
struct MRG32k3aMantissaGen
    gen::MRG32k3aGen
end
MRG32k3aMantissaGen() = MRG32k3aMantissaGen(MRG32k3aGen())

next_stream!(g::MRG32k3aMantissaGen) = MRG32k3aMantissa(next_stream!(g.gen))

# PCG64 and PCG64DXSM with jumps of a power of two -----------------------------

const _PCG_POW2_STREAM    = UInt128(1) << 96
const _PCG_POW2_SUBSTREAM = UInt128(1) << 64

"""
    PCGPow2{V}(state::UInt128)

The package's `PCGRNG{V}` at `state`, except that `next_substream!` jumps 2^64
steps instead of 2^64 + 1.
"""
struct PCGPow2{V} <: AbstractRNG
    rng::RandomDataStreams.PCGRNG{V}
end
PCGPow2{V}(state::UInt128) where {V} = PCGPow2{V}(RandomDataStreams.PCGRNG{V}(state))

@inline Random.rand(r::PCGPow2, ::Type{Float64}) = rand(r.rng, Float64)
@inline Random.rand(r::PCGPow2, ::Type{UInt32})  = rand(r.rng, UInt32)
@inline Random.rand(r::PCGPow2, ::Type{UInt64})  = rand(r.rng, UInt64)

function next_substream!(r::PCGPow2{V}) where {V}
    g = r.rng
    g.Cg = g.Bg = RandomDataStreams._lcg_advance(g.Bg, _PCG_POW2_SUBSTREAM,
                                                 RandomDataStreams._pcg_mult(Val(V)))
    return r
end

"""
    PCGPow2Gen{V}(seed)

Hands out `PCGPow2{V}` streams 2^96 steps apart, starting from the state the
package's `PCGGen{V}(seed)` starts from, so that stream 1 is the package's.
"""
mutable struct PCGPow2Gen{V}
    next::UInt128         # the state at the start of the next stream
end
PCGPow2Gen{V}(seed::AbstractVector{<:Integer}) where {V} =
    PCGPow2Gen{V}(RandomDataStreams.PCGGen{V}(seed).nextSeed)

function next_stream!(g::PCGPow2Gen{V}) where {V}
    r = PCGPow2{V}(g.next)
    g.next = RandomDataStreams._lcg_advance(g.next, _PCG_POW2_STREAM,
                                            RandomDataStreams._pcg_mult(Val(V)))
    return r
end
