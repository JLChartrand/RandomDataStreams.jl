# The fast stream and substream jumps against reference computations: the
# tables of the xoshiro families against stepping the generator, the in-place
# matrix products of the MRGs against `MatVecModM`, PCG's precomputed affine
# maps against modular exponentiation in BigInt, and the counter-based key
# increment against the vector one it replaced. Every stream the package hands
# out depends on these, so each is checked on random inputs, on the extremes,
# and through the public `next_stream!` and `next_substream!`. Then the draw
# suites of test/draws.jl, which create a stream per value, against explicit
# loops.

using Test, Random, RandomDataStreams
const RJ = RandomDataStreams

@testset "fast stream jumps agree with the reference" begin

    @testset "xoshiro tables against stepping" begin
        rng = Random.Xoshiro(20261231)
        for N in (2, 4, 8)
            for (consts, jumped) in ((RJ._short_jump_consts(Val(N)), RJ._short_jumped),
                                     (RJ._long_jump_consts(Val(N)), RJ._long_jumped))
                for _ in 1:200
                    s = ntuple(_ -> rand(rng, UInt64), Val(N))
                    @test jumped(s) == RJ._jump(consts, s)
                end
                for b in 0:64N-1           # the single bits the tables are made of
                    e = ntuple(i -> i == b ÷ 64 + 1 ? UInt64(1) << (b % 64) : UInt64(0), Val(N))
                    @test jumped(e) == RJ._jump(consts, e)
                end
                ones = ntuple(_ -> typemax(UInt64), Val(N))
                @test jumped(ones) == RJ._jump(consts, ones)
            end
        end
    end

    @testset "xoshiro streams and substreams" begin
        for G in (Xoroshiro128pGen, Xoroshiro128ppGen, Xoshiro256ssGen, Xoshiro256plusGen,
                  Xoshiro512pGen, Xoshiro512ppGen)
            g = G(12345)
            s = Tuple(get_state(g))
            N = length(s)
            for _ in 1:100
                r = next_stream!(g)
                @test r.Ig == s && r.Bg == s && r.Cg == s
                s = RJ._jump(RJ._long_jump_consts(Val(N)), s)
            end
            @test Tuple(get_state(g)) == s
            r = next_stream!(G(7))
            b = r.Bg
            for _ in 1:20
                next_substream!(r)
                b = RJ._jump(RJ._short_jump_consts(Val(N)), b)
                @test r.Bg == b && r.Cg == b
            end
            r = next_stream!(G(8))
            i = r.Ig
            long_jump!(r)
            @test r.Ig == RJ._jump(RJ._long_jump_consts(Val(N)), i)
        end
    end

    @testset "the tables are built once, by any thread" begin
        for N in (2, 4, 8)
            t = RJ._jump_table(RJ._LONG_TABLES[RJ._table_index(Val(N))], RJ._long_jump_consts(Val(N)))
            @test t === RJ._jump_table(RJ._LONG_TABLES[RJ._table_index(Val(N))], RJ._long_jump_consts(Val(N)))
            @test length(t) == 256 * 8N
        end
        cache = RJ._JumpTable{4}(nothing)
        tables = fetch.([Threads.@spawn RJ._jump_table(cache, RJ._JUMP_256) for _ in 1:8])
        @test all(t -> t === tables[1], tables)
        @test tables[1] == RJ._build_jump_table(RJ._JUMP_256)
    end

    @testset "stream creation allocates the stream and nothing else" begin
        # The MRGs allocated two to six times the stream, in temporary
        # vectors; PCG walked the bits of the jump distance.
        jump_alloc(g) = (next_stream!(g); @allocated next_stream!(g))
        for G in (MRG32k3aGen, MRG63k3aGen, PCG64Gen, PCG64DXSMGen)
            @test jump_alloc(G(1)) <= 1.5 * Base.summarysize(next_stream!(G(1)))
        end
    end

    @testset "MRG32k3a and MRG63k3a: in-place products against MatVecModM" begin
        rng = Random.Xoshiro(1)
        for (P, mats) in ((RJ.PMF,   (:A1p127, :A2p127, :A1p76, :A2p76)),
                          (RJ.PMF63, (:A1p250, :A2p250, :A1p150, :A2p150, :A1p0, :A2p0)))
            for name in mats
                A = getfield(P, name)
                m = startswith(String(name), "A1") ? P.m1 : P.m2
                for o in (0, 3), _ in 1:500
                    v = rand(rng, 0:m-1, 6)
                    w = copy(v)
                    P.MatVecModM!(w, o, A, m)
                    @test w[o+1:o+3] == P.MatVecModM(A, v[o+1:o+3], m)
                    rest = setdiff(1:6, o+1:o+3)
                    @test w[rest] == v[rest]
                end
                v = fill(m - 1, 6)
                w = copy(v)
                P.MatVecModM!(w, 0, A, m)
                @test w[1:3] == P.MatVecModM(A, v[1:3], m)
            end
            @test_throws InexactError P.MatVecModM!([-1, 0, 0, 0, 0, 0], 0, getfield(P, mats[1]), P.m1)
        end
    end

    @testset "MRG streams and substreams" begin
        jumped(P, A1, A2, s) = vcat(P.MatVecModM(A1, s[1:3], P.m1), P.MatVecModM(A2, s[4:6], P.m2))
        P = RJ.PMF
        g = MRG32k3aGen(12345)
        s = copy(g.seed)
        for _ in 1:200
            r = next_stream!(g)
            @test r.Ig == s && r.Bg == s && r.Cg == s
            @test r.Ig !== g.seed
            s = jumped(P, P.A1p127, P.A2p127, s)
        end
        @test g.seed == s
        r = next_stream!(MRG32k3aGen(99))
        b = copy(r.Bg)
        for _ in 1:50
            next_substream!(r)
            b = jumped(P, P.A1p76, P.A2p76, b)
            @test r.Bg == b && r.Cg == b
        end

        Q = RJ.PMF63
        g = MRG63k3aGen(12345)
        s = copy(g.seed)
        for _ in 1:200
            r = next_stream!(g)
            @test get_state(r) == s
            s = jumped(Q, Q.A1p250, Q.A2p250, s)
        end
        @test g.seed == s
        r = next_stream!(MRG63k3aGen(99))
        b = copy(r.Bg)
        for _ in 1:50
            next_substream!(r)
            b = jumped(Q, Q.A1p150, Q.A2p150, b)
            @test r.Bg == b && r.Cg == b
        end
        # the constructor steps the seed once and copies it, rather than stepping three times
        rng = Random.Xoshiro(2)
        for _ in 1:200
            v = vcat(rand(rng, 0:Q.m1-1, 3), rand(rng, 0:Q.m2-1, 3))
            Q.checkseed(v) || continue
            @test RJ._step63(v) == jumped(Q, Q.A1p0, Q.A2p0, v)
            r = MRG63k3a(v)
            @test r.Cg == r.Bg == r.Ig == RJ._step63(v)
            @test r.Cg !== r.Bg && r.Bg !== r.Ig && r.Cg !== r.Ig
        end
        @test RJ._step63(view(collect(0:7), 2:7)) == jumped(Q, Q.A1p0, Q.A2p0, collect(1:6))
        @test_throws BoundsError RJ._step63([1, 2, 3, 4, 5])
    end

    @testset "PCG: precomputed jumps against modular exponentiation" begin
        # s -> a^D s + c (a^D - 1)/(a - 1) modulo 2^128, the quotient taken exactly
        # by computing a^D modulo 2^128 (a - 1).
        function reference(s::UInt128, D::UInt128, a::UInt128)
            M = big(2)^128
            p = powermod(big(a), big(D), M * (big(a) - 1))
            geometric = (p - 1) ÷ (big(a) - 1)
            return UInt128(mod(p * big(s) + big(RJ.PCG_INCREMENT) * geometric, M))
        end
        rng = Random.Xoshiro(3)
        for V in (:xsl_rr, :dxsm)
            a = RJ._pcg_mult(Val(V))
            for (jump, D) in ((RJ._pcg_short(Val(V)), RJ._PCG_SHORT_JUMP), (RJ._pcg_long(Val(V)), RJ._PCG_LONG_JUMP))
                for s in (zero(UInt128), typemax(UInt128), (rand(rng, UInt128) for _ in 1:100)...)
                    @test RJ._lcg_apply(jump, s) == reference(s, D, a)
                    @test RJ._lcg_apply(jump, s) == RJ._lcg_advance(s, D, a)
                end
            end
        end
        for (G, V) in ((PCG64Gen, :xsl_rr), (PCG64DXSMGen, :dxsm))
            g = G(12345)
            s = get_state(g)
            for _ in 1:100
                r = next_stream!(g)
                @test get_state(r) == s
                s = reference(s, RJ._PCG_LONG_JUMP, RJ._pcg_mult(Val(V)))
            end
            @test get_state(g) == s
        end
    end

    @testset "counter-based keys: the tuple increment" begin
        function reference(seed::NTuple{K,W}) where {K,W}
            words = collect(seed)
            for i in K:-1:1
                words[i] += one(W)
                words[i] == zero(W) || break
            end
            return NTuple{K,W}(words)
        end
        rng = Random.Xoshiro(4)
        for W in (UInt32, UInt64), K in (1, 2, 4)
            cases = [ntuple(_ -> zero(W), Val(K)), ntuple(_ -> typemax(W), Val(K)),
                     ntuple(i -> i == K ? typemax(W) : zero(W), Val(K)),
                     ntuple(i -> i == 1 ? zero(W) : typemax(W), Val(K)),
                     (ntuple(_ -> rand(rng, W), Val(K)) for _ in 1:50)...]
            for s in cases
                @test RJ._increment_seed(s) === reference(s)
            end
        end
        # measured inside a function: at the top of a testset, Julia 1.10 boxes
        # the tuple the call returns, which says nothing of the increment
        inc_alloc(s) = (RJ._increment_seed(s); @allocated RJ._increment_seed(s))
        @test inc_alloc((UInt32(1), typemax(UInt32))) == 0
        @test inc_alloc((UInt64(7), typemax(UInt64), typemax(UInt64), zero(UInt64))) == 0
    end
end

@isdefined(StreamDrawsGen) || include("draws.jl")

@testset "the draw suites of the package's generators" begin
    # StreamDrawsGen against an explicit loop: value i of each of the streams
    # one generator makes, then of those of the next root.
    families = ((() -> MRG32k3aGen(), MRG32k3aGen), (() -> MRG63k3aGen(), MRG63k3aGen),
                (() -> Xoroshiro128pGen(5), Xoroshiro128pGen), (() -> Xoshiro512ppGen(5), Xoshiro512ppGen),
                (() -> PhiloxGen(), PhiloxGen), (() -> Threefry4x64Gen(), Threefry4x64Gen),
                (() -> PCG64DXSMGen(5), PCG64DXSMGen))
    for (make, seeded) in families, i in (1, 2, 3)
        g = StreamDrawsGen(make, seeded, i)
        for root in 0:2
            gen = root == 0 ? make() : seeded(root)
            want = Float64[]
            for _ in 1:40
                r = next_stream!(gen)
                push!(want, [rand(r, Float64) for _ in 1:i][i])
            end
            d = next_stream!(g)
            @test [rand(d, Float64) for _ in 1:40] == want
        end
    end
    @test_throws ArgumentError StreamDrawsGen(MRG32k3aGen, MRG32k3aGen, 0)
    # Philox4x32-10's draws 1 and 2 are the two halves of each key's first block
    g = PhiloxGen()
    d1 = next_stream!(StreamDrawsGen(PhiloxGen, PhiloxGen, 1))
    d2 = next_stream!(StreamDrawsGen(PhiloxGen, PhiloxGen, 2))
    for _ in 1:10
        r = next_stream!(g)
        @test rand(d1, Float64) == rand(r, Float64)
        @test rand(d2, Float64) == rand(r, Float64)
    end
end
