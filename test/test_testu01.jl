
using RandomDataStreams
using Test

@isdefined(check_smallcrush) || include("testu01_support.jl")

# TestU01 calls back into Julia through a C function pointer, so the callback
# must be inferred as Float64: the generator tables below have an abstract
# element type, and a closure written over one of their entries directly would
# return Any. Going through this barrier specialises on the runtime type and
# closes over something concrete.
single_stream(rng) = () -> rand(rng, Float64)


@testset "battery guard" begin
    # The platform failure is skipped; anything else must not be swallowed.
    # Verified here rather than trusted, since the skip branch is unreachable
    # on the platforms where the suite normally runs.
    @test run_battery(() -> error("cfunction: closures are not supported on this platform"),
                      "guard") === nothing
    @test run_battery(() -> 42, "guard") == 42
    @test_throws ErrorException run_battery(() -> error("boom"), "guard")
end

@testset "the reversed suite: low bits first, as TestU01 reads them" begin
    # scripts/testu01/validate.jl's `reversed` suite hands TestU01
    # bitreverse(rand(rng, UInt32)) through a bit generator. For the xoshiro
    # and xoroshiro generators that UInt32 is the low half of the 64-bit output,
    # so bit 0 of the output becomes bit 31 of the word; TestU01's uniform is
    # the word over 2^32, read here through unif01_StripD as a battery reads it.
    # Stream 1 of the harness's Xoroshiro128+, from the harness's seed.
    seed = RandomDataStreams._splitmix_words(UInt64(12345), 2)
    a = next_stream!(Xoroshiro128pGen(seed))
    b = deepcopy(a)
    c = deepcopy(a)
    words = [rand(b, UInt64) for _ in 1:8]
    @test [rand(c, UInt32) for _ in 1:8] == [w % UInt32 for w in words]
    rev = [bitreverse(w % UInt32) for w in words]
    @test [(r >> 31) % Bool for r in rev] == [w % Bool for w in words]
    @test [bitreverse(r) for r in rev] == [w % UInt32 for w in words]
    seen = run_battery(() -> TU01.withgen(TU01.bitgen(() -> bitreverse(rand(a, UInt32)),
                                                      "Xoroshiro128p reversed")) do g
                           [TU01.stripd(g) for _ in 1:8]
                       end, "reversed")
    seen === nothing || @test seen == [r * 0x1p-32 for r in rev]
end

@testset "the callback hands TestU01 what a native generator would" begin
    # TestU01's own MRG32k3a and the package's give the same numbers from the
    # published state, one from inside the library and one through the Julia
    # callback every battery here goes through, so their SmallCrush statistics
    # must agree double for double. A difference would mean the path itself
    # changes what the batteries see. The native generator needs no callback,
    # and runs where the closures do not.
    native = TU01.withgen(TU01.ulec_mrg32k3a()) do g
        silently(() -> TU01.smallcrush(g))
    end
    @test length(native) == 15
    ours = check_smallcrush(() -> TU01.Gen(single_stream(MRG32k3a()), "MRG32k3a()"),
                            "SmallCrush / MRG32k3a()")
    ours === nothing || @test [s.p for s in native] == [s.p for s in ours]
    # and TestU01's AES, the reference the CollisionOver calibration uses
    aes = TU01.withgen(TU01.aes(UInt8.(1:16))) do g
        silently(() -> TU01.smallcrush(g))
    end
    @test length(aes) == 15 && isempty(TU01.suspects(aes))
end

@testset "one battery call holds 200 p-values" begin
    # The table of statistics per test, against the batteries' own sizes.
    for (b, n) in TU01.NTESTS
        @test length(TU01.STATISTICS[b]) == n
    end
    @test [sum(TU01.STATISTICS[b]) for b in (:smallcrush, :crush, :bigcrush, :alphabit, :rabbit)] ==
          [15, 144, 160, 17, 40]
    # SmallCrush test by test, against TestU01 itself.
    counts = TU01.withgen(TU01.aes(UInt8.(1:16))) do g
        map(1:10) do t
            rep = zeros(Cint, 11)
            rep[t + 1] = 1
            length(silently(() -> TU01.repeat_battery(:smallcrush, g, rep)))
        end
    end
    @test counts == TU01.STATISTICS[:smallcrush]
    # A test named twice is run once: rep[] is set, not added to.
    @test TU01.npvalues(:bigcrush, [22, 22, 23], 16) == 192
    @test TU01.npvalues(:bigcrush, Int[], 3) == 0
    # BigCrush's test 22, ClosePairs, 34 times: 204 p-values, refused before
    # anything runs.
    rep = zeros(Cint, 107)
    rep[23] = 34
    @test TU01.npvalues(:bigcrush, rep) == 204
    refused = try
        TU01.withgen(g -> TU01.repeat_battery(:bigcrush, g, rep), TU01.aes(UInt8.(1:16)))
        false
    catch e
        e isa ErrorException && occursin("204 p-values", e.msg)
    end
    @test refused
end

@testset "CollisionOver on small alphabets: the corrected law" begin
    # At q = 0 every clump is one collision and the recursion is the Poisson
    # law, which can be checked term by term.
    λ = 3.5
    pois(n) = exp(-λ) * λ^n / Float64(factorial(big(n)))
    for c in 0:15
        left, right = TU01.polya_aeppli_tails(c, λ, 0)
        @test left ≈ sum(pois, 0:c) rtol = 1e-12
        @test right ≈ sum(pois, c:60) rtol = 1e-12
    end
    # At q > 0, the mean it was given and the variance clumping predicts.
    μ, q = 50.0, 1 / 4
    cdf = [TU01.polya_aeppli_tails(c, μ, q)[1] for c in 0:600]
    pmf = diff([0.0; cdf])
    m = sum((0:600) .* pmf)
    @test sum(pmf) ≈ 1 rtol = 1e-12
    @test m ≈ μ rtol = 1e-10
    @test sum(((0:600) .- m) .^ 2 .* pmf) ≈ μ * (1 + q) / (1 - q) rtol = 1e-10

    # Pinned to the reanalysis of the archived BigCrush campaigns, which
    # computes the corrected law another way -- a Poisson mixture of negative
    # binomials, with SciPy (reanalyze.py, papers repository, bd50b70) -- and to
    # the p-values TestU01 returned for the same counts, in those runs'
    # pvalues.tsv.
    for (count, d, t, testu01, corrected) in [
            (1500, 4, 21, 0.00015403264362272764, 0.0026767217370104613),  # Xoshiro512pp, single
            (1243, 4, 21, 0.9995407424782214, 0.994996584218327),          # MRG32k3a, 16 x 8
            (1506, 8, 14, 8.3050441977342e-5, 0.00046289324023464324),     # Philox4x32-10, 16 x 8
            (1242, 8, 14, 0.999584584588777, 0.9984335349022355),          # Xoroshiro128p, 64 x 1
            (1482, 2^21, 2, 0.0008585563014616375, 0.0008585607752520025)] # Threefry4x32-20, 256 x 2
        @test TU01.collisionover_p(count, 30, 20_000_000, d, t; q = 0) ≈ testu01 atol = 1e-9
        @test TU01.collisionover_p(count, 30, 20_000_000, d, t) ≈ corrected atol = 1e-12
    end

    # Crush's CollisionOver and Rabbit's MultinomialBitsOver, pinned the same
    # way to the reanalysis of the archived Crush and Rabbit runs
    # (wsc/correction-rabbit-crush/reanalyze.py, papers repository, 03a2e51):
    # the seven suspects it cleared, and two at d = 1024 and 32.
    for (count, d, t, testu01, corrected) in [
            (373, 4, 20, 0.9999565668930541, 0.9989068275982168),       # PCG64, single
            (523, 4, 20, 0.0009335576599934717, 0.008232588361485558),  # Threefry4x32-20, single
            (506, 32, 8, 0.009502662680893151, 0.011549947463131314),   # PCG64, interleaved
            (510, 1024, 4, 0.0057651008291626565, 0.0058067838383550185)] # Xoshiro512pp, interleaved
        @test TU01.collisionover_p(count, 10, 10_000_000, d, t; q = 0) ≈ testu01 atol = 1e-9
        @test TU01.collisionover_p(count, 10, 10_000_000, d, t) ≈ corrected atol = 1e-12
    end
    for (count, testu01, corrected) in [
            (5063, 0.9999972174884532, 0.9957345522462532),       # PCG64DXSM
            (5662, 0.00014863034709572086, 0.018512876170263308),  # Xoshiro256p
            (5723, 4.636708809109153e-6, 0.005344138286136289)]    # Xoshiro256ss
        @test TU01.bitsover_p(count, 30, 9_942_048, 38; q = 0) ≈ testu01 atol = 1e-8
        @test TU01.bitsover_p(count, 30, 9_942_048, 38) ≈ corrected atol = 1e-12
    end

    # The correction never makes a class more severe, at any count a run can
    # plausibly give. replay.jl relies on it: it starts from the tests TestU01
    # singled out and drops the ones the correction clears, which can only be
    # right if the correction never singles out a test TestU01 did not.
    severity = Dict(:pass => 0, :suspect => 1, :fail => 2)
    worse = [(d, c) for (d, t) in ((2^21, 2), (2^14, 3), (64, 7), (8, 14), (4, 21))
             for c in 0:3000
             if severity[TU01.classify(TU01.collisionover_p(c, 30, 20_000_000, d, t))] >
                severity[TU01.classify(TU01.collisionover_p(c, 30, 20_000_000, d, t; q = 0))]]
    @test isempty(worse)
    worse = [(d, c) for (d, t) in ((2^20, 2), (1024, 4), (32, 8), (4, 20)) for c in 0:1500
             if severity[TU01.classify(TU01.collisionover_p(c, 10, 10_000_000, d, t))] >
                severity[TU01.classify(TU01.collisionover_p(c, 10, 10_000_000, d, t; q = 0))]]
    @test isempty(worse)
    worse = [c for c in 3000:8000
             if severity[TU01.classify(TU01.bitsover_p(c, 30, 9_942_048, 38))] >
                severity[TU01.classify(TU01.bitsover_p(c, 30, 9_942_048, 38; q = 0))]]
    @test isempty(worse)
end

@testset "CollisionOver on small alphabets: the counts, from the log" begin
    # Two CollisionOver blocks as TestU01 prints them, and between them another
    # test that prints a collision count of its own, which must not be taken.
    block(r, d, t, count) = """
        smultin_MultinomialOver test:
        -----------------------------------------------
           N = 30,  n = 20000000,  r = $(lpad(r, 2)),   d = $d,   t = $(lpad(t, 2)),
               Sparse =   TRUE

        -----------------------------------------------
        Results of CollisionOver test:

        POISSON approximation                 :
        Expected number of collisions = N*Mu  :     1364.24
        Observed number of collisions         :     $count
        p-value of test                       :    0.59

        """
    permut = """
        smultin_Multinomial test:
        -----------------------------------------------
           N = 20,  n = 20000000,  r =  0,   t = 14,
        -----------------------------------------------
        Test Results for Collisions

        Expected number of collisions = N*Mu  :    45879.47
        Observed number of collisions         :    45775

        """
    log = tempname()
    write(log, block(0, 4, 21, 1500) * permut * block(28, 4, 21, 1243))
    @test TU01.collision_counts(log) ==
          [(N = 30, n = 20_000_000, r = 0, d = 4, t = 21, count = 1500),
           (N = 30, n = 20_000_000, r = 28, d = 4, t = 21, count = 1243)]
    @test TU01.corrected_tests(:bigcrush, log) ==
          Dict(11 => TU01.collisionover_p(1500, 30, 20_000_000, 4, 21),
               12 => TU01.collisionover_p(1243, 30, 20_000_000, 4, 21))
    @test isempty(TU01.corrected_tests(:crush, log))

    # What a repeat battery of tests 11 and 12 returns, with TestU01's p-values
    # for those counts: corrected in place, judged on the corrected p-value.
    stats = [TU01.Statistic(0, "CollisionOver, t = 21", 0.00015403264362272764),
             TU01.Statistic(1, "CollisionOver, t = 21", 0.9995407424782214)]
    fixed = TU01.correct(:bigcrush, stats, log)
    @test [s.p for s in fixed] == [s.p for s in stats]
    @test fixed[1].corrected ≈ 0.0026767217370104613 atol = 1e-12
    @test fixed[2].corrected ≈ 0.994996584218327 atol = 1e-12
    @test TU01.classify(stats[1]) === :suspect && TU01.classify(fixed[1]) === :pass
    @test isempty(TU01.suspects(fixed)) && length(TU01.suspects(stats)) == 2
    # Blocks that are not the battery's are refused (BigCrush's N and n are not
    # Crush's), and a statistic of another test is left alone.
    @test_throws ErrorException TU01.correct(:crush, stats, log)
    @test TU01.correct(:smallcrush, stats, log) == stats
    other = [TU01.Statistic(0, "SerialOver, r = 0", 0.5); stats]
    @test TU01.correct(:bigcrush, other, log)[1] === other[1]
    # A log that does not account for the statistics is refused, not guessed at.
    @test_throws ErrorException TU01.correct(:bigcrush, stats[1:1], log)        # one block too many
    @test_throws ErrorException TU01.correct(:bigcrush, reverse(stats), log)   # paired wrong
    quiet = tempname()
    write(quiet, permut)
    @test_throws ErrorException TU01.correct(:bigcrush, stats, quiet)
    rm(log); rm(quiet)
end

@testset "MultinomialBitsOver in Rabbit: the count, from the log" begin
    # Rabbit's test 1 as TestU01 prints it, after a dense MultinomialBitsOver of
    # the kind Alphabit runs, which prints no collision test and must be skipped.
    dense = """
        smultin_MultinomialBitsOver test:
        -----------------------------------------------
           N =  2,  n = 536870912,  r =  0,   s = 32,   L =    8,
               Sparse =  FALSE

        -----------------------------------------------
        Test Results for Delta =  -1.0000

        Kolmogorov-Smirnov+ statistic = D+    :    0.55

        """
    sparse = """
        smultin_MultinomialBitsOver test:
        -----------------------------------------------
           N = 30,  n = 9942048,  r =  0,   s = 32,   L =   38,
               Sparse =   TRUE

               Number of bits = n = 9942048
               Number of cells = 2^L =       274877906944
               EColl = n^2 / (2k) =  179.7967678
               Hashing =   TRUE

               Collision test
               CollisionOver:   density = n / k =  1 /   27648.02
               Expected number of collisions = Mu =     179.79

        -----------------------------------------------
        Results of CollisionOver test:

        POISSON approximation                 :
        Expected number of collisions = N*Mu  :     5393.80
        Observed number of collisions         :     5723
        p-value of test                       :  4.6e-6    *****

        """
    log = tempname()
    write(log, dense * sparse)
    @test TU01.collision_counts(log) == [(N = 30, n = 9_942_048, r = 0, d = 2, t = 38, count = 5723)]
    @test TU01.corrected_tests(:rabbit, log) == Dict(1 => TU01.bitsover_p(5723, 30, 9_942_048, 38))
    stats = [TU01.Statistic(0, "MultinomialBitsOver", 4.636708809109153e-6),
             TU01.Statistic(1, "ClosePairsBitMatch, t = 2", 0.5)]
    fixed = TU01.correct(:rabbit, stats, log)
    @test fixed[1].corrected ≈ 0.005344138286136289 atol = 1e-12
    @test fixed[2] === stats[2]
    @test TU01.classify(stats[1]) === :suspect && TU01.classify(fixed[1]) === :pass
    # a p-value the count does not give back is refused
    @test_throws ErrorException TU01.correct(:rabbit, [TU01.Statistic(0, "MultinomialBitsOver", 0.5)], log)
    rm(log)
end

@testset "TestU01 SmallCrush Validation" begin
    # TestU01 tests take a bit of time, but validate the generator's statistical quality
    
    generators = [
        ("MRG32k3a", MRG32k3aGen),
        ("MRG63k3a", MRG63k3aGen),
        ("Xoshiro256+", () -> Xoshiro256plusGen([0x01, 0x02, 0x03, 0x04])),
        ("Philox4x32-10", PhiloxGen),
        ("Philox4x64-10", Philox4x64Gen),
        ("Threefry4x64-20", Threefry4x64Gen),
        ("Threefry4x32-20", Threefry4x32Gen),
        ("PCG64", () -> PCG64Gen(20260830)),
        ("PCG64DXSM", () -> PCG64DXSMGen(20260830))
    ]

    for (name, gen_init) in generators
        @testset "$name" begin
            rng = next_stream!(gen_init())          # Float64 in (0, 1)
            check_smallcrush(() -> TU01.Gen(single_stream(rng), name),
                             "SmallCrush / $name")
        end
    end
end
