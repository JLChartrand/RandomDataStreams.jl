using Random

import Base.rand

# ---------------------------------------------------------------------------
# Counter-based random number generators (CBRNGs).
#
# A CBRNG produces its output block as a keyed bijection of a counter,
# `R = b_K(C)`, instead of iterating a state transition. Every family in this
# file shares that skeleton: a counter, a key, the block of words most recently
# produced, and the position of the next unconsumed word in that block. Only
# the bijection `bijection(Val(B), ctr, key)` differs between variants, so a
# new family (Philox4x64, Threefry, ARS, ...) only has to supply that one
# method plus its `_variant_name`.
# ---------------------------------------------------------------------------

"""
    CBRNG{B,W,N,K}

Counter-based generator, where `B` names the bijection, `W` is the word type,
`N` the number of words in an output block and `K` the number of key words.
Concrete aliases (`PhiloxRNG`, `Philox4x64RNG`, ...) are what user code
normally names.

Streams are indexed by the key, substreams by the high half of the counter;
see [`next_stream!`](@ref) and [`next_substream!`](@ref).
"""
mutable struct CBRNG{B,W,N,K} <: AbstractStreamableRNG
    ctr::UInt128            # index of the *next* block to produce
    key::NTuple{K,W}        # stream identifier
    buffer::NTuple{N,W}     # block most recently produced
    idx::Int                # position of the next word in `buffer`

    CBRNG{B,W,N,K}(ctr::UInt128, key::NTuple{K,W}, buffer::NTuple{N,W}, idx::Int) where {B,W,N,K} =
        new{B,W,N,K}(ctr, key, buffer, idx)
end

# `idx = N + 1` marks an exhausted buffer: the first draw then produces a block.
CBRNG{B,W,N,K}(key::NTuple{K,W}, ctr::UInt128 = UInt128(0)) where {B,W,N,K} =
    CBRNG{B,W,N,K}(ctr, key, ntuple(_ -> zero(W), Val(N)), N + 1)

CBRNG{B,W,N,K}(key::AbstractVector{<:Integer}, ctr::UInt128 = UInt128(0)) where {B,W,N,K} =
    CBRNG{B,W,N,K}(_key_tuple(CBRNG{B,W,N,K}, key), ctr)

CBRNG{B,W,N,K}() where {B,W,N,K} = CBRNG{B,W,N,K}(ntuple(_ -> zero(W), Val(K)))

# Uniform constructor: an integer seed selects the key through splitmix64, the
# same expansion `Random.seed!` uses. To address a specific key and counter --
# the stateless path -- pass them explicitly instead.
CBRNG{B,W,N,K}(seed::Integer) where {B,W,N,K} =
    CBRNG{B,W,N,K}(NTuple{K,W}([w % W for w in _splitmix_words(UInt64(seed), K)]))

copy(rng::CBRNG{B,W,N,K}) where {B,W,N,K} =
    CBRNG{B,W,N,K}(rng.ctr, rng.key, rng.buffer, rng.idx)

function _key_tuple(::Type{<:CBRNG{B,W,N,K}}, key::AbstractVector{<:Integer}) where {B,W,N,K}
    length(key) == K ||
        throw(ArgumentError("a $(_variant_name(CBRNG{B,W,N,K})) key must have $K $W elements"))
    return NTuple{K,W}(W.(key))
end

# Counter geometry -------------------------------------------------------------
# The counter is kept as a native UInt128: incrementing it costs one add, with
# no carry loop. A block of N words of type W addresses N*8*sizeof(W) counter
# bits; anything wider than 128 bits is simply left at zero.

@inline _ctr_bits(::Type{W}, ::Val{N}) where {W,N} = min(128, N * 8 * sizeof(W))

@inline function _ctr_mask(::Type{W}, ::Val{N}) where {W,N}
    b = _ctr_bits(W, Val(N))
    return b >= 128 ? typemax(UInt128) : (UInt128(1) << b) - UInt128(1)
end

# Substreams split the counter in half: the high bits index the substream.
@inline _substream_shift(::Type{W}, ::Val{N}) where {W,N} = _ctr_bits(W, Val(N)) ÷ 2

@inline _ctr_words(::Type{W}, ::Val{N}, c::UInt128) where {W,N} =
    ntuple(i -> (c >> ((i - 1) * 8 * sizeof(W))) % W, Val(N))

# Raw generator output ---------------------------------------------------------

"""
Raw output of one word of the generator: the next unconsumed word of the
current block, producing a new block (and bumping the counter) once the block
is exhausted.
"""
@inline function next_word(rng::CBRNG{B,W,N,K}) where {B,W,N,K}
    if rng.idx > N
        rng.buffer = bijection(Val(B), _ctr_words(W, Val(N), rng.ctr), rng.key)
        rng.ctr = (rng.ctr + UInt128(1)) & _ctr_mask(W, Val(N))
        rng.idx = 1
    end
    val = @inbounds rng.buffer[rng.idx]      # refill above guarantees 1 <= idx <= N
    rng.idx += 1
    return val
end

"""
Raw 64-bit output of the generator. Families with 32-bit words pair two
consecutive words, low word first; 64-bit families return one word.
"""
@inline next(rng::CBRNG{B,UInt64}) where {B} = next_word(rng)

@inline function next(rng::CBRNG{B,UInt32}) where {B}
    lo = next_word(rng)
    hi = next_word(rng)
    return (UInt64(hi) << 32) | UInt64(lo)
end

@inline _next32(rng::CBRNG{B,UInt32}) where {B} = next_word(rng)
@inline _next32(rng::CBRNG{B,UInt64}) where {B} = next_word(rng) % UInt32

# Random API -------------------------------------------------------------------
# `rng_native_52` tells Julia the generator can hand out 52 good bits directly,
# which selects the fast Float64 path.

Random.rng_native_52(::CBRNG) = UInt64

rand(rng::CBRNG, ::Random.SamplerType{UInt32}) = _next32(rng)
rand(rng::CBRNG, ::Random.SamplerType{UInt64}) = next(rng)

"""
Return a random Float64 in (0, 1): the top 52 bits of the 64-bit output, as an
odd multiple of 2^-53.
"""
rand(rng::CBRNG) = _u01(Float64, next(rng))

# the sampler form, so that `rand(rng, Float64)` and arrays agree with it; the
# block-wise `rand!` below applies the same conversion
rand(rng::CBRNG, ::Random.SamplerTrivial{Random.CloseOpen01_64}) = rand(rng)

"""
Generates a `Float32` in (0, 1) from any counter-based generator: the top 23
bits of the draw `rand(rng, UInt32)` would return, as an odd multiple of 2^-24.
A family with 32-bit words therefore spends one word per `Float32`, not the two
a `Float64` takes.
"""
rand(rng::CBRNG, ::Random.SamplerTrivial{Random.CloseOpen01{Float32}}) =
    _u01(Float32, _next32(rng))

"""
Generates a `Float16` in (0, 1) from any counter-based generator: the top 10
bits of the draw `rand(rng, UInt32)` would return, as an odd multiple of 2^-11.
"""
rand(rng::CBRNG, ::Random.SamplerTrivial{Random.CloseOpen01{Float16}}) =
    _u01(Float16, _next32(rng))

# Full Random-API coverage for integer and character types, mirroring the
# derivation used for the xoshiro families.

rand(rng::CBRNG, ::Random.SamplerType{Bool}) = (_next32(rng) >> 31) == 1

for T in (UInt8, UInt16)
    @eval rand(rng::CBRNG, ::Random.SamplerType{$T}) = _next32(rng) % $T
end

rand(rng::CBRNG, ::Random.SamplerType{UInt128}) =
    (UInt128(next(rng)) << 64) | UInt128(next(rng))

for (S, U) in ((Int8, UInt8), (Int16, UInt16), (Int32, UInt32), (Int64, UInt64), (Int128, UInt128))
    @eval rand(rng::CBRNG, ::Random.SamplerType{$S}) = reinterpret($S, rand(rng, $U))
end

rand(rng::CBRNG, ::Random.SamplerType{Char}) = Char(rand(rng, 0x0000:0xd7ff))

# Bulk generation ---------------------------------------------------------------
#
# Drawing one value at a time reloads and rewrites the counter, the block buffer
# and the index on every call; measured against the raw bijection rate, that
# accounting is roughly a third of the cost of a counter-based draw. When a
# whole array is asked for, the blocks can go straight into it with the state
# touched once per block instead.
#
# The values produced are exactly those the scalar path would have produced, in
# the same order: the fast loop only runs while the generator sits on a block
# boundary, and the ragged head and tail go through the ordinary draw path.

"`true` when the next draw will start a fresh block."
@inline _block_aligned(rng::CBRNG{B,W,N,K}) where {B,W,N,K} = rng.idx == N + 1

@inline function _next_block!(rng::CBRNG{B,W,N,K}) where {B,W,N,K}
    blk = bijection(Val(B), _ctr_words(W, Val(N), rng.ctr), rng.key)
    rng.ctr = (rng.ctr + one(UInt128)) & _ctr_mask(W, Val(N))
    rng.buffer = blk
    return blk
end

"Fill `A` with native words, a whole block at a time."
function _fill_words!(rng::CBRNG{B,W,N,K}, A::AbstractArray{W}) where {B,W,N,K}
    i, stop = firstindex(A), lastindex(A)
    while i <= stop && !_block_aligned(rng)          # at most N ordinary draws
        @inbounds A[i] = next_word(rng)
        i += 1
    end
    while i + N - 1 <= stop
        blk = _next_block!(rng)
        @inbounds for j in 1:N
            A[i + j - 1] = blk[j]
        end
        i += N
    end
    while i <= stop                                  # tail, buffered as usual
        @inbounds A[i] = next_word(rng)
        i += 1
    end
    return A
end

"Fill `A` with `f` applied to raw 64-bit outputs, a whole block at a time."
function _fill_u64!(f::F, rng::CBRNG{B,UInt64,N,K}, A::AbstractArray) where {F,B,N,K}
    i, stop = firstindex(A), lastindex(A)
    for _ in 1:N
        (i > stop || _block_aligned(rng)) && break
        @inbounds A[i] = f(next(rng))
        i += 1
    end
    if _block_aligned(rng)
        while i + N - 1 <= stop
            blk = _next_block!(rng)
            @inbounds for j in 1:N
                A[i + j - 1] = f(blk[j])
            end
            i += N
        end
    end
    while i <= stop
        @inbounds A[i] = f(next(rng))
        i += 1
    end
    return A
end

function _fill_u64!(f::F, rng::CBRNG{B,UInt32,N,K}, A::AbstractArray) where {F,B,N,K}
    i, stop = firstindex(A), lastindex(A)
    # A 64-bit draw takes two words, so the pairing can sit off the block
    # boundary if the caller has been mixing 32- and 64-bit draws; then the
    # loop below simply never triggers and everything goes the ordinary way.
    for _ in 1:N
        (i > stop || _block_aligned(rng)) && break
        @inbounds A[i] = f(next(rng))
        i += 1
    end
    if _block_aligned(rng)
        half = N ÷ 2
        while i + half - 1 <= stop
            blk = _next_block!(rng)
            @inbounds for j in 1:half
                A[i + j - 1] = f((UInt64(blk[2j]) << 32) | UInt64(blk[2j - 1]))
            end
            i += half
        end
    end
    while i <= stop
        @inbounds A[i] = f(next(rng))
        i += 1
    end
    return A
end

"""
    open01(u::UInt64) -> Float64
    open01(u::UInt32) -> Float32

Map a raw generator word to a uniform value in `(0, 1)`: the conversion every
floating-point draw of a counter-based generator applies, scalar or array.
Exposed so that a kernel producing raw words -- the package's CUDA extension, or
one of your own built on [`philox4x32_10`](@ref) -- matches the CPU bit for bit.
A `UInt64` word gives a `Float64` from its top 52 bits, a `UInt32` word a
`Float32` from its top 23, each as an odd multiple of `2^-53` (`2^-24`). The one
floating-point operation is a subtraction whose exact result is representable,
so every IEEE 754 device computes the same value.
"""
@inline open01(u::UInt64) = _u01(Float64, u)
@inline open01(u::UInt32) = _u01(Float32, u)

Random.rand!(rng::CBRNG{B,W,N,K}, A::Array{W}, ::Random.SamplerType{W}) where {B,W,N,K} =
    _fill_words!(rng, A)

Random.rand!(rng::CBRNG{B,UInt32,N,K}, A::Array{UInt64}, ::Random.SamplerType{UInt64}) where {B,N,K} =
    _fill_u64!(identity, rng, A)

Random.rand!(rng::CBRNG, A::Array{Float64},
             ::Random.SamplerTrivial{Random.CloseOpen01{Float64}}) =
    _fill_u64!(open01, rng, A)

# Draws addressed by position ----------------------------------------------------
#
# The k-th floating-point draw from a given position, as a pure function of the
# key, the block counter and k: the same words, in the same order, through the
# same `open01` as the stream object. A GPU kernel fills element k of an array
# this way -- by block, through `_fill_block!` below -- which is what makes a device fill agree with
# the CPU bit for bit from any starting position. The test suite checks these
# functions against the stream object on the CPU, so the agreement does not rest
# on having a GPU to test with.
#
# The counter travels as two 64-bit halves: not every GPU backend lowers 128-bit
# integer arithmetic, and an add with carry is all that is needed.

# Words per draw: a Float64 takes 64 bits -- two 32-bit words, low first, as
# `next` pairs them, or one 64-bit word; a narrower float takes the 32-bit draw
# `_next32` returns, one word of either width.
@inline _words_per_draw(::Type{Float64}, ::Type{UInt32}) = 2
@inline _words_per_draw(::Type{Float64}, ::Type{UInt64}) = 1
@inline _words_per_draw(::Type{<:Union{Float16,Float32}}, ::Type{W}) where {W} = 1

# `_ctr_words` for a counter given as (hi, lo): word i holds bits
# (i-1)*w ... i*w-1 of the 128-bit counter, and nothing beyond bit 127.
@inline function _ctr_words(::Type{W}, ::Val{N}, hi::UInt64, lo::UInt64) where {W,N}
    return ntuple(Val(N)) do i
        s = (i - 1) * 8 * sizeof(W)
        s < 64 ? (lo >> s) % W : s < 128 ? (hi >> (s - 64)) % W : zero(W)
    end
end

# Block `b` past the block (hi, lo).
@inline function _block_at(::Type{<:CBRNG{B,W,N,K}}, key::NTuple{K,W},
                           hi::UInt64, lo::UInt64, b::UInt64) where {B,W,N,K}
    lo2, carry = Base.add_with_overflow(lo, b)
    return bijection(Val(B), _ctr_words(W, Val(N), hi + UInt64(carry), lo2), key)
end

# Word `j` (0-based, known only at run time) of a block. A chain of selects
# rather than an index: indexing a tuple with a run-time value makes a GPU
# kernel spill the block to local memory, which cost a quarter of its fill rate.
@inline _pick(t::NTuple{N}, j) where {N} = _pick(t, j, Val(N))
@inline _pick(t::Tuple, j, ::Val{1}) = @inbounds t[1]
@inline _pick(t::Tuple, j, ::Val{M}) where {M} =
    ifelse(j == M - 1, (@inbounds t[M]), _pick(t, j, Val(M - 1)))

# Word `g` (0-based) counted from the start of the block (hi, lo).
@inline function _word_at(::Type{G}, key, hi::UInt64, lo::UInt64, g::UInt64) where {B,W,N,K,G<:CBRNG{B,W,N,K}}
    b, j = divrem(g, UInt64(N))
    return _pick(_block_at(G, key, hi, lo, b), j)
end

@inline _word32(w::UInt32) = w
@inline _word32(w::UInt64) = w % UInt32

"""
    _draw_at(T, G, key, hi, lo, w0, k) -> T

The `k`-th draw of type `T` (0-based) from the position whose next word is word
`w0` of the block `(hi, lo)`, for a generator of type `G` keyed with `key`:
exactly what the stream object at that position returns on its `k+1`-th call to
`rand(rng, T)`.
"""
@inline _draw_at(::Type{T}, ::Type{G}, key, hi::UInt64, lo::UInt64, w0::Int, k::Int) where
        {T<:Union{Float16,Float32},G<:CBRNG} =
    _u01(T, _word32(_word_at(G, key, hi, lo, (w0 + k) % UInt64)))

@inline _draw_at(::Type{Float64}, ::Type{G}, key, hi::UInt64, lo::UInt64, w0::Int, k::Int) where
        {B,N,K,G<:CBRNG{B,UInt64,N,K}} =
    open01(_word_at(G, key, hi, lo, (w0 + k) % UInt64))

@inline _draw_at(::Type{Float64}, ::Type{G}, key, hi::UInt64, lo::UInt64, w0::Int, k::Int) where
        {B,N,K,G<:CBRNG{B,UInt32,N,K}} =
    _draw_at(Float64, G, key, hi, lo, w0, k, Val(true))

# A Float64 of a 32-bit family is a pair of words, which straddles two blocks
# only when the draws start on an odd word. `Val(false)` promises they do not,
# so that a kernel carries no code for the second block: the code alone, never
# executed, cost a fifth of the fill rate.
@inline function _draw_at(::Type{Float64}, ::Type{G}, key, hi::UInt64, lo::UInt64, w0::Int, k::Int,
                          ::Val{S}) where {B,N,K,G<:CBRNG{B,UInt32,N,K},S}
    b, j = divrem((w0 + 2k) % UInt64, UInt64(N))
    blk = _block_at(G, key, hi, lo, b)
    wlo = _pick(blk, j)
    whi = S && j + 1 == N ? _block_at(G, key, hi, lo, b + UInt64(1))[1] : _pick(blk, j + UInt64(1))
    return open01((UInt64(whi) << 32) | UInt64(wlo))
end

# every other draw takes a single word and never straddles: the flag is moot
@inline _draw_at(::Type{T}, ::Type{G}, key, hi::UInt64, lo::UInt64, w0::Int, k::Int, ::Val) where
        {T,G<:CBRNG} =
    _draw_at(T, G, key, hi, lo, w0, k)

# Draws addressed by block -------------------------------------------------------
#
# `_draw_at` computes a whole block for every draw, and a block holds four
# words: a Float32 fill computed each block four times, and lost half the
# device's rate to it. `_fill_block!` is the same fill organised by block: it
# computes block `b` once and writes every draw whose first word lies in it --
# up to N draws of one word, N/2 of two -- with the values `_draw_at` gives,
# which the test suite checks on the CPU. A kernel runs it with one thread per
# block. The one draw that can straddle into the next block, the last pair of
# a 32-bit family started on an odd word, takes that block's first word, and
# only when `straddle` says it can happen.

# The value of a draw from its words: the conversions `_draw_at` applies.
@inline _draw_from(::Type{Float64}, ::Type{UInt32}, wlo::UInt32, whi::UInt32) =
    open01((UInt64(whi) << 32) | UInt64(wlo))
@inline _draw_from(::Type{Float64}, ::Type{UInt64}, w::UInt64) = open01(w)
@inline _draw_from(::Type{T}, ::Type{W}, w::W) where {T<:Union{Float16,Float32},W} = _u01(T, _word32(w))

"""
    _blocks_spanned(U, W, N, w0, n) -> Int

How many blocks a fill of `n` draws of type `U` touches, starting at word `w0`
of its first block: the threads a block-per-thread kernel launches.
"""
@inline _blocks_spanned(::Type{U}, ::Type{W}, N::Int, w0::Int, n::Int) where {U,W} =
    n == 0 ? 0 : fld(w0 + _words_per_draw(U, W) * n - 1, N) + 1

"""
    _fill_block!(A, f, U, G, key, hi, lo, w0, n, b, straddle) -> nothing

Write `A[k + 1] = f(_draw_at(U, G, key, hi, lo, w0, k))`, converted to the
element type of `A`, for every `k < n` whose first word lies in block `b`
(0-based) past the block `(hi, lo)`, computing that block once. Over
`b = 0 : _blocks_spanned(...) - 1` it fills `A` with exactly the values the
position-addressed draws give.
"""
@inline function _fill_block!(A, f::F, ::Type{U}, ::Type{G}, key, hi::UInt64, lo::UInt64,
                              w0::Int, n::Int, b::Int, ::Val{S}) where {F,U,B,W,N,K,G<:CBRNG{B,W,N,K},S}
    wpd = _words_per_draw(U, W)
    # draw k starts at word w0 + wpd k, counted from block 0's first word
    klo = max(0, cld(N * b - w0, wpd))
    khi = min(n - 1, fld(N * b + N - 1 - w0, wpd))
    klo > khi && return nothing
    blk = _block_at(G, key, hi, lo, UInt64(b))
    for k in klo:khi
        j = w0 + wpd * k - N * b                       # its first word's place in the block
        u = if U === Float64 && W === UInt32
            whi = S && j + 1 == N ? _block_at(G, key, hi, lo, UInt64(b + 1))[1] : _pick(blk, j + 1)
            _draw_from(Float64, UInt32, _pick(blk, j), whi)
        else
            _draw_from(U, W, _pick(blk, j))
        end
        @inbounds A[k + 1] = convert(eltype(A), f(u))
    end
    return nothing
end

"""
    _draw_position(rng::CBRNG) -> (hi, lo, w0)

Where the next draw of `rng` starts: the block holding its next word, as two
64-bit halves, and the offset of that word in the block.
"""
@inline function _draw_position(rng::CBRNG{B,W,N,K}) where {B,W,N,K}
    blk = rng.idx > N ? rng.ctr : (rng.ctr - UInt128(1)) & _ctr_mask(W, Val(N))
    return (blk >> 64) % UInt64, blk % UInt64, rng.idx > N ? 0 : rng.idx - 1
end

"""
    _skip_draws!(rng::CBRNG, T, n) -> rng

Leave `rng` exactly where `n` calls to `rand(rng, T)` would: counter, buffered
block and index. What a device fill does to the host object after the kernel
has computed the draws with [`_draw_at`](@ref).
"""
function _skip_draws!(rng::CBRNG{B,W,N,K}, ::Type{T}, n::Integer) where {B,W,N,K,T}
    n == 0 && return rng
    hi, lo, w0 = _draw_position(rng)
    last = UInt128(w0) + UInt128(n) * UInt128(_words_per_draw(T, W)) - UInt128(1)
    b, j = divrem(last, UInt128(N))
    blk = ((UInt128(hi) << 64) | UInt128(lo)) + b
    blk &= _ctr_mask(W, Val(N))
    rng.buffer = bijection(Val(B), _ctr_words(W, Val(N), blk), rng.key)
    rng.ctr = (blk + UInt128(1)) & _ctr_mask(W, Val(N))
    rng.idx = Int(j) + 2
    return rng
end

# Streams and substreams -------------------------------------------------------
# A stream is a key; a substream is a slice of the counter space of that key.

@inline function _seek_substream!(rng::CBRNG{B,W,N,K}, s::Integer) where {B,W,N,K}
    rng.ctr = (UInt128(s) << _substream_shift(W, Val(N))) & _ctr_mask(W, Val(N))
    rng.idx = N + 1                      # discard whatever is left of the block
    return rng
end

@inline _substream_index(rng::CBRNG{B,W,N,K}) where {B,W,N,K} =
    rng.ctr >> _substream_shift(W, Val(N))

"""
    next_substream!(rng) -> rng

Move the generator to the start of the next substream: a jump of
`2^(_substream_shift)` blocks in the counter (2^64 blocks for Philox4x32-10).
"""
next_substream!(rng::CBRNG) = _seek_substream!(rng, _substream_index(rng) + 1)

"""
    reset_substream!(rng) -> rng

Rewind the generator to the beginning of its current substream.
"""
reset_substream!(rng::CBRNG) = _seek_substream!(rng, _substream_index(rng))

"""
    reset_stream!(rng) -> rng

Rewind the generator to the very beginning of its current stream (counter 0).
"""
reset_stream!(rng::CBRNG) = _seek_substream!(rng, 0)

"""
    get_state(rng::CBRNG) -> (ctr, key, buffer, idx)

Full internal state: the index of the next block to produce, the key, the block
most recently produced and the position of the next word to consume in it.
"""
get_state(rng::CBRNG) = (rng.ctr, rng.key, rng.buffer, rng.idx)

"""
    set_state!(rng::CBRNG, state) -> rng

Restores the current position of the stream from a `get_state(rng)` value: the
counter, the key, the buffered block and the index within it.
"""
function set_state!(rng::CBRNG{B,W,N,K}, state) where {B,W,N,K}
    ctr, key, buffer, idx = state
    rng.ctr = UInt128(ctr)
    rng.key = NTuple{K,W}(key)
    rng.buffer = NTuple{N,W}(buffer)
    rng.idx = Int(idx)
    return rng
end

"""
    srand!(rng::CBRNG, key) -> rng

Reseeds the stream with `key` (a tuple or a vector of key words) and rewinds
its counter to the start of the stream.
"""
function srand!(rng::CBRNG{B,W,N,K}, key::NTuple{K,W}) where {B,W,N,K}
    rng.key = key
    return reset_stream!(rng)
end

srand!(rng::CBRNG{B,W,N,K}, key::AbstractVector{<:Integer}) where {B,W,N,K} =
    srand!(rng, _key_tuple(typeof(rng), key))

"""
Given a random number generator, jumps n words forward if n > 0 (or -n words
backwards if n < 0), where

if e > 0, let n = 2^e + c;
if e < 0, let n = -2^(-e) + c;
if e = 0, let n = c.

The unit is one `rand(rng)` draw, the same as for every other generator of the
package. A draw takes 64 bits, so it consumes two words of a 32-bit family and
one word of a 64-bit one. The distance is reduced modulo the counter space, so
any magnitude is accepted. The stream and substream boundaries are not
affected, only the current position.
"""
function advance_state!(rng::CBRNG{B,W,N,K}, e::Integer, c::Integer) where {B,W,N,K}
    n = if e == 0
        BigInt(c)
    elseif e > 0
        BigInt(2)^BigInt(e) + BigInt(c)
    else
        -BigInt(2)^BigInt(-e) + BigInt(c)
    end

    n *= 8 ÷ sizeof(W)                   # draws -> words: 64 bits per draw

    # `ctr` points at the next block, so a loaded buffer sits one block behind.
    pos = rng.idx > N ? BigInt(rng.ctr) * N : (BigInt(rng.ctr) - 1) * N + (rng.idx - 1)
    span = (BigInt(_ctr_mask(W, Val(N))) + 1) * N          # words in the counter space
    blk, off = divrem(mod(pos + n, span), N)

    rng.ctr = UInt128(blk)
    rng.idx = N + 1
    for _ in 1:off                       # re-enter the block at the right word
        next_word(rng)
    end
    return rng
end

# Two-argument `show` is what interpolation, `@show` and container display call,
# so it stays on one line; the full dump belongs to `text/plain`.
function show(io::IO, rng::CBRNG{B,W,N,K}) where {B,W,N,K}
    print(io, _variant_name(typeof(rng)), "(key = ", collect(rng.key),
          ", ctr = 0x", string(rng.ctr, base = 16, pad = 32),
          ", idx = ", rng.idx, ")")
end

function show(io::IO, ::MIME"text/plain", rng::CBRNG{B,W,N,K}) where {B,W,N,K}
    print(io, "Full state of ", _variant_name(typeof(rng)), " generator:\n",
          "key = ", collect(rng.key), "\n",
          "ctr = 0x", string(rng.ctr, base = 16, pad = 32), "\n",
          "idx = ", rng.idx)
end

# Stream generators ------------------------------------------------------------

"""
    CBGen{B,W,N,K}

Hands out independent [`CBRNG`](@ref) streams, each with its own key. Concrete
aliases (`PhiloxGen`, `Philox4x64Gen`, ...) are what user code normally names.

The generator walks an odometer over the *seeds* `0, 1, 2, ...` and maps each
one through the family's key schedule [`stream_key`](@ref) to obtain the actual
key; see that function for why the two are not the same thing.
"""
mutable struct CBGen{B,W,N,K} <: AbstractRNGStream
    nextSeed::NTuple{K,W}
end

CBGen{B,W,N,K}() where {B,W,N,K} = CBGen{B,W,N,K}(ntuple(_ -> zero(W), Val(K)))
CBGen{B,W,N,K}(seed::AbstractVector{<:Integer}) where {B,W,N,K} =
    CBGen{B,W,N,K}(_key_tuple(CBRNG{B,W,N,K}, seed))

# Uniform constructor: a plain integer seed, expanded through splitmix64 into
# the key words, so that `PhiloxGen(12345)` means the same kind of thing as
# `MRG32k3aGen(12345)`.
CBGen{B,W,N,K}(seed::Integer) where {B,W,N,K} =
    CBGen{B,W,N,K}(NTuple{K,W}([w % W for w in _splitmix_words(UInt64(seed), K)]))

"""
    stream_key(::Val{B}, seed) -> key

Key schedule of the family `B`: the bijection mapping the seed of a stream —
the position `0, 1, 2, ...` walked by [`CBGen`](@ref), or a value the user
supplied through `srand!` — to the key the bijection is actually keyed with.

The default is the identity, which is what Philox uses: L'Ecuyer et al. (2021,
Sec. 3) report that consecutive small keys are safe there, on the strength of
the statistical testing of Salmon et al. (2011) and the ten rounds of encoding.

A family whose bijection is weak for structured keys **must** override this
method with a schedule that hashes the seed. The paper's worked example is
Squares (Widynski 2020): key `0` makes the output identically zero, and a small
key `k` makes roughly the first `2^16 / k` outputs zero, so handing out the
seeds `1, 2, ..., s` as keys "will be very bad unless the keys are hashed to
random-looking values by another mechanism".
"""
stream_key(::Val, seed::NTuple{K,W}) where {K,W} = seed

"""
    next_stream!(gen) -> rng

Returns the next independent stream and moves the generator on to the following
seed. Seeds are walked in lexicographic order and mapped through
[`stream_key`](@ref), a bijection, so distinct streams never share a key and
their counter spaces cannot overlap.
"""
function next_stream!(gen::CBGen{B,W,N,K}) where {B,W,N,K}
    seed = gen.nextSeed
    gen.nextSeed = _increment_seed(seed)
    return CBRNG{B,W,N,K}(stream_key(Val(B), seed))
end

# Odometer increment over the seed words, least significant word last.
@inline function _increment_seed(seed::NTuple{K,W}) where {K,W}
    s = seed
    for i in K:-1:1
        w = s[i] + one(W)
        s = Base.setindex(s, w, i)
        w == zero(W) || break            # no carry out of this word
    end
    return s
end

"""
    get_state(gen::CBGen) -> NTuple{K,W}

Seed that the next `next_stream!` call will use. This is the position in the
key schedule, not the key itself; the two coincide only when
[`stream_key`](@ref) is the identity.
"""
get_state(gen::CBGen) = gen.nextSeed

"""
    srand!(gen::CBGen, seed) -> gen

Resets the seed that the next `next_stream!` call will use.
"""
function srand!(gen::CBGen{B,W,N,K}, seed::NTuple{K,W}) where {B,W,N,K}
    gen.nextSeed = seed
    return gen
end

srand!(gen::CBGen{B,W,N,K}, seed::AbstractVector{<:Integer}) where {B,W,N,K} =
    srand!(gen, _key_tuple(CBRNG{B,W,N,K}, seed))

"""
    set_state!(gen::CBGen, seed) -> gen

Restores the seed of the next stream, as returned by `get_state(gen)`.
"""
set_state!(gen::CBGen, seed) = srand!(gen, seed)

show(io::IO, gen::CBGen{B,W,N,K}) where {B,W,N,K} =
    print(io, _variant_name(CBRNG{B,W,N,K}), "Gen(next = ", collect(gen.nextSeed), ")")

function show(io::IO, ::MIME"text/plain", gen::CBGen{B,W,N,K}) where {B,W,N,K}
    print(io, "Seed for next ", _variant_name(CBRNG{B,W,N,K}), " generator:\n",
          collect(gen.nextSeed))
end
