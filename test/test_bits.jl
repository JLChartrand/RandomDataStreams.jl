# Statistical testing of the INTEGER paths, at the bit level.
#
# The Crush batteries of TestU01 examine the 30 most significant bits of the
# U(0,1) outputs (L'Ecuyer, Nadeau-Chamard, Chen & Lebar 2021, Sec. 6), so the
# SmallCrush run in test_testu01.jl says nothing about how a generator builds a
# machine integer. For a generator whose native output *is* a word -- Philox
# 4x32, Threefry 4x32 -- that is the same stream and needs no separate test.
# For the others the integer is a construction, and a construction has to be
# tested for itself:
#
#   * MRG32k3a assembles 16-bit chunks, and MRG63k3a 32-bit chunks, of
#     z = (x1 - x2) mod m1, whose modulus is not a power of two. MRG32k3a's
#     UInt64 previously had a second implementation, built from the mantissas
#     of two [1,2) draws, which failed here with six p-values at 0 -- bit 12
#     came out set in two draws out of three -- while passing every U(0,1)
#     battery. This file is the regression net for that.
#   * The 64-bit counter-based families take the low half of a cipher word.
#   * Xoshiro256+ takes the low 32 bits of an additive scrambler, whose lowest
#     bits Blackman & Vigna document as linearly weak. SmallCrush does not
#     resolve that weakness; passing here is not a clearance for those bits.
#   * PCG takes the low 32 bits of its permuted output. For XSL-RR the rotation
#     mixes them; DXSM ends in a multiplication, whose low bits depend on fewer
#     input bits than its high ones, so both are worth their own run.

using RandomDataStreams
using Test
using Random

@isdefined(check_smallcrush) || include("testu01_support.jl")

"Split each 64-bit draw into its two halves, low first."
function halves_of_u64(rng)
    buf = Ref(UInt64(0))
    high = Ref(false)
    return function ()
        if high[]
            high[] = false
            return (buf[] >>> 32) % UInt32
        else
            buf[] = rand(rng, UInt64)
            high[] = true
            return buf[] % UInt32
        end
    end
end

@testset "TestU01 SmallCrush on the integer paths" begin
    streams = [
        ("MRG32k3a UInt32",        () -> (m = MRG32k3a(); () -> rand(m, UInt32))),
        ("MRG32k3a UInt64",        () -> halves_of_u64(MRG32k3a())),
        ("MRG63k3a UInt32",        () -> (m = MRG63k3a(); () -> rand(m, UInt32))),
        ("MRG63k3a UInt64",        () -> halves_of_u64(MRG63k3a())),
        ("Philox4x64-10 UInt32",   () -> (r = next_stream!(Philox4x64Gen()); () -> rand(r, UInt32))),
        ("Threefry4x64-20 UInt32", () -> (r = next_stream!(Threefry4x64Gen()); () -> rand(r, UInt32))),
        ("Xoshiro256+ UInt32",     () -> (r = Xoshiro256p(UInt64[1, 2, 3, 4]); () -> rand(r, UInt32))),
        ("PCG64 UInt32",           () -> (r = PCG64(20260830); () -> rand(r, UInt32))),
        ("PCG64DXSM UInt32",       () -> (r = PCG64DXSM(20260830); () -> rand(r, UInt32))),
    ]

    for (name, mk) in streams
        @testset "$name" begin
            check_smallcrush(() -> TU01.bitgen(mk(), name), "bits / $name")
        end
    end
end


"""
    linear_complexity(s) -> Int

The length of the shortest linear recurrence over GF(2) that generates the bit
sequence `s` (Berlekamp-Massey). A random sequence of n bits has about n/2.
"""
function linear_complexity(s::AbstractVector{Bool})
    n = length(s)
    c = falses(n + 1); c[1] = true      # connection polynomial
    b = falses(n + 1); b[1] = true      # its value before the last length change
    L, m = 0, -1
    for i in 0:n-1
        d = s[i+1]
        for j in 1:L
            d ⊻= c[j+1] & s[i-j+1]
        end
        d || continue
        t = copy(c)
        shift = i - m
        for j in 0:n-shift
            b[j+1] && (c[j+shift+1] ⊻= true)
        end
        if 2L <= i
            L, m, b = i + 1 - L, i, t
        end
    end
    return L
end

@testset "the + scramblers' lowest bit is linear" begin
    # What the `reversed` suite of scripts/testu01/validate.jl puts first:
    # bit 0 of the output. For `+` it is the sum modulo 2 of the low bits of two
    # state words, a linear function of a state that evolves linearly over
    # GF(2), so its linear complexity is at most the state size (Blackman and
    # Vigna 2021); `++` and `**` pass it through additions and multiplications
    # whose carries make it look random. Streams 1 from the harness's seeds.
    @test linear_complexity(Bool[1, 0, 1, 0, 1, 0, 1, 0]) == 2
    @test linear_complexity(Bool[0, 0, 0, 1]) == 4
    seeded(G, k) = next_stream!(G(RandomDataStreams._splitmix_words(UInt64(12345), k)))
    low(r, n) = [rand(r, UInt64) % Bool for _ in 1:n]
    for (G, k) in ((Xoroshiro128pGen, 2), (Xoshiro256plusGen, 4), (Xoshiro512pGen, 8))
        @test linear_complexity(low(seeded(G, k), 2000)) <= 64k
    end
    for (G, k) in ((Xoroshiro128ppGen, 2), (Xoroshiro128ssGen, 2), (Xoshiro256ppGen, 4),
                   (Xoshiro256ssGen, 4), (Xoshiro512ppGen, 8), (Xoshiro512ssGen, 8))
        @test abs(linear_complexity(low(seeded(G, k), 2000)) - 1000) <= 10
    end
end
