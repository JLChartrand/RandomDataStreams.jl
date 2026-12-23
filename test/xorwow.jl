# XORWOW as cuRAND implements it -----------------------------------------------
#
# cuRAND's default generator: Marsaglia's xorwow, a five-word xorshift whose
# output has a Weyl sequence added to it (curand_kernel.h, `curand`,
# `curand_init`). It is not one of this package's generators and is not
# exported by it: it is here so that the TestU01 harness can test the streams
# a GPU program most commonly gets, the way cuRAND hands them out.
#
# cuRAND's streams are subsequences. `curand_init(seed, subsequence, offset)`
# scrambles the 64-bit seed into the six words of the state, then moves the
# xorshift part 2^67 steps per subsequence and `offset` steps more. The
# xorshift is linear over GF(2), so a jump of any length is a 160 × 160 bit
# matrix; cuRAND ships precomputed powers of the one-step matrix, and here they
# are computed once, by repeated squaring, on first use. The Weyl word only
# counts steps: `offset` steps add offset × 362437 to it, and a jump of 2^67
# steps adds nothing modulo 2^32.
#
# `XORWOWGen()` hands out cuRAND seeds 0, 1, 2, ... as streams, each at
# subsequence 0, and `next_substream!` moves to the next subsequence of the same
# seed. Those are cuRAND's two ways of giving each thread its own generator:
# `curand_init(seed, thread, 0)`, the one its documentation recommends, and
# `curand_init(thread, 0, 0)`, cheaper to set up but only "usually"
# uncorrelated. The harness's `substreams` suite tests the first, and its
# `interleaved` suite the second.
#
# The harness includes this file, as it does tu01.jl: like TestU01, XORWOW is
# something the package is validated with, not something it ships. runtests.jl
# checks it against words cuRAND produced itself, through both its APIs.

using Random
import RandomDataStreams: next_stream!, next_substream!

const _XORWOW_WEYL = UInt32(362437)

@inline function _xorwow_step(v::NTuple{5,UInt32})
    t = v[1] ⊻ (v[1] >> 2)
    return (v[2], v[3], v[4], v[5], (v[5] ⊻ (v[5] << 4)) ⊻ (t ⊻ (t << 1)))
end

# A GF(2)-linear map on the 160 bits of the xorshift state, as the images of
# the 160 unit vectors: bit b of word w is column 32(w - 1) + b + 1.
const _Cols = Vector{NTuple{5,UInt32}}

function _apply(m::_Cols, v::NTuple{5,UInt32})
    acc = (0x00000000, 0x00000000, 0x00000000, 0x00000000, 0x00000000)
    @inbounds for w in 1:5, b in 0:31
        if (v[w] >> b) & 0x1 == 0x1
            c = m[32(w - 1) + b + 1]
            acc = (acc[1] ⊻ c[1], acc[2] ⊻ c[2], acc[3] ⊻ c[3], acc[4] ⊻ c[4], acc[5] ⊻ c[5])
        end
    end
    return acc
end

_compose(a::_Cols, b::_Cols) = [_apply(a, c) for c in b]     # a ∘ b

function _unit(j)
    w, b = divrem(j - 1, 32)
    return ntuple(i -> i == w + 1 ? UInt32(1) << b : 0x00000000, 5)
end

# STEP[i] = M^(2^(i-1)) for i = 1:64, M the one-step matrix; SEQ[i] =
# M^(2^(67 + i - 1)), the jump of 2^(i-1) subsequences.
const _XORWOW_POWERS = Ref{Tuple{Vector{_Cols},Vector{_Cols}}}()

function _xorwow_powers()
    isassigned(_XORWOW_POWERS) && return _XORWOW_POWERS[]
    m = [_xorwow_step(_unit(j)) for j in 1:160]
    step = _Cols[m]
    for _ in 2:64
        push!(step, _compose(step[end], step[end]))
    end
    j = step[end]                            # M^(2^63)
    for _ in 64:67
        j = _compose(j, j)                   # M^(2^67) after four squarings
    end
    seq = _Cols[j]
    for _ in 2:64
        push!(seq, _compose(seq[end], seq[end]))
    end
    _XORWOW_POWERS[] = (step, seq)
    return _XORWOW_POWERS[]
end

function _jump(v::NTuple{5,UInt32}, n::UInt64, powers::Vector{_Cols})
    i = 1
    while n != 0
        n & 0x1 == 0x1 && (v = _apply(powers[i], v))
        n >>= 1
        i += 1
    end
    return v
end

"""
    XORWOW(seed, subsequence = 0, offset = 0)

cuRAND's XORWOW at `curand_init(seed, subsequence, offset)`. `rand(r, UInt32)`
is `curand`, and `rand(r, Float64)` is `curand_uniform_double`: 53 bits from two
consecutive words, in (0, 1).
"""
mutable struct XORWOW <: AbstractRNG
    v::NTuple{5,UInt32}
    d::UInt32
    seed::UInt64
    subsequence::UInt64
    start::NTuple{5,UInt32}       # the xorshift state at the start of `subsequence`
end

function XORWOW(seed::Integer, subsequence::Integer = 0, offset::Integer = 0)
    s = UInt64(seed)
    s0 = (s % UInt32) ⊻ 0xaad26b49           # hex in curand_kernel.h too
    s1 = ((s >> 32) % UInt32) ⊻ 0xf7dcefdd
    t0 = UInt32(1099087573) * s0               # curand_kernel.h's constants,
    t1 = UInt32(2591861531) * s1               # in its own decimal
    d = UInt32(6615241) + t1 + t0
    v = (UInt32(123456789) + t0, UInt32(362436069) ⊻ t0, UInt32(521288629) + t1,
         UInt32(88675123) ⊻ t1, UInt32(5783321) + t0)
    step, seq = _xorwow_powers()
    v = _jump(v, UInt64(subsequence), seq)
    start = v
    v = _jump(v, UInt64(offset), step)
    d += (UInt64(offset) % UInt32) * _XORWOW_WEYL
    return XORWOW(v, d, s, UInt64(subsequence), start)
end

@inline function Random.rand(r::XORWOW, ::Type{UInt32})
    r.v = _xorwow_step(r.v)
    r.d += _XORWOW_WEYL
    return r.v[5] + r.d
end

@inline function Random.rand(r::XORWOW, ::Type{Float64})
    x = rand(r, UInt32)
    y = rand(r, UInt32)
    z = UInt64(x) ⊻ (UInt64(y) << 21)
    return z * 0x1p-53 + 0x1p-54
end

"""
    next_substream!(r::XORWOW) -> r

The start of the next subsequence of the same seed, 2^67 steps after the start
of the current one. The Weyl word is where `curand_init(seed, subsequence + 1,
0)` puts it: the seed's own, since a jump of 2^67 steps leaves it unchanged.
"""
function next_substream!(r::XORWOW)
    _, seq = _xorwow_powers()
    r.subsequence += 1
    r.start = _apply(seq[1], r.start)
    r.v = r.start
    fresh = XORWOW(r.seed)
    r.d = fresh.d
    return r
end

"cuRAND seeds 0, 1, 2, ... as streams, each at subsequence 0."
mutable struct XORWOWGen
    next::UInt64
end
XORWOWGen() = XORWOWGen(0)

function next_stream!(g::XORWOWGen)
    r = XORWOW(g.next)
    g.next += 1
    return r
end

# curand_uniform ---------------------------------------------------------------
#
# cuRAND's single-precision uniform: one 32-bit word x, as
# `x * CURAND_2POW32_INV + CURAND_2POW32_INV / 2.0f` in float (curand_kernel.h,
# `_curand_uniform`). CURAND_2POW32_INV is 2^-32 exactly, so the product is exact
# and fused or separate roundings give the same float: Float32(x), x rounded to
# 24 significant bits, times 2^-32, plus 2^-33. It is the same function of the
# word for every cuRAND generator, XORWOW and Philox4_32_10 alike.
#
# It returns 1.0f when x rounds to 2^32, for the 128 words x >= 0xffffff80, and
# TestU01 must not be handed 1.0: `(long)(d * u)` is then d, one past the last
# cell. 1.0 is handed over as 0.0, which is the same point on the circle and
# leaves every other value, and every bit TestU01 reads of it, as it was.

"cuRAND's `curand_uniform` of the word `x`: a Float32 in (0, 1]."
curand_uniform(x::UInt32) = Float32(x) * Float32(2.0^-32) + Float32(2.0^-33)

"""
    CurandUniform(rng)

`rng`'s 32-bit words through `curand_uniform`: `rand(r, Float64)` is the float
widened, 1.0 excepted, which is 0.0 (see above). `rand(r, UInt32)` is the word.
"""
struct CurandUniform{R} <: AbstractRNG
    rng::R
end

"`u` as TestU01 is handed it: widened, with 1.0 as 0.0 (see above)."
tu01_value(u::Float32) = u == 1f0 ? 0.0 : Float64(u)

@inline Random.rand(r::CurandUniform, ::Type{Float64}) =
    tu01_value(curand_uniform(rand(r.rng, UInt32)))
@inline Random.rand(r::CurandUniform, ::Type{UInt32}) = rand(r.rng, UInt32)
next_substream!(r::CurandUniform) = (next_substream!(r.rng); r)

"The streams of a stream generator, each through `curand_uniform`."
struct CurandUniformGen{G}
    gen::G
end
next_stream!(g::CurandUniformGen) = CurandUniform(next_stream!(g.gen))
