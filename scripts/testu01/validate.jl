#!/usr/bin/env julia

# On-demand TestU01 validation.
#
# This is NOT part of `Pkg.test()`, and must not become part of it: the package
# test suite verifies that an installation works, and runs SmallCrush only.
# Crush takes hours and BigCrush the better part of a day per generator, which
# is a validation exercise -- for a release, or for a paper -- not an
# installation check.
#
#     julia scripts/testu01/validate.jl --list
#     julia scripts/testu01/validate.jl --battery=crush --generator=Xoshiro256p
#     julia scripts/testu01/validate.jl --battery=alphabit --suite=bits
#
# Options
#   --battery=<name>                      default smallcrush; see BATTERIES
#   --suite=single|interleaved|substreams|bits|reversed|all
#                                         default single; `all` is single,
#                                         interleaved and bits
#   --generator=<name>|all                default all, the package's own;
#                                         cuRAND's XORWOW, XORWOW-uniform,
#                                         Philox4x32-10-uniform, Julia's
#                                         task streams (JuliaTasks-...),
#                                         the development defects
#                                         (MRG32k3a-mantissa, PCG64-pow2,
#                                         PCG64DXSM-pow2) and the draw
#                                         suites (<name>-draw1, -draw2) by
#                                         name only
#   --streams=<n>                         streams of the interleaved and
#                                         substreams suites (64)
#   --values=<n>                          values per stream in turn (1)
#   --skip=<n>                            streams to pass over first (0); for
#                                         the substreams suite, substreams of
#                                         stream 1. See "Skipping" below
#   --bits=<n>                            bits for alphabit/rabbit (2^30)
#   --out=<dir>                           default testu01-results
#   --list                                print the plan and exit
#   --quiet                               summary only, no per-test reports
#
# Each run writes three things: the battery's own TestU01 report, to its own log
# file; one line per statistic in `pvalues.tsv`, taken from `bbattery_pVal[]`
# rather than from the printed report, so the p-values are the doubles the
# library computed and can be classified without parsing anything; and one line
# in `summary.tsv` recording the run, its cost and how many statistics it
# singled out. The CollisionOver statistics of BigCrush and Crush, and Rabbit's
# MultinomialBitsOver, are classified on a corrected p-value, which
# `pvalues.tsv` carries beside TestU01's (see `TU01.correct`).
#
# Skipping. The seeds are fixed, so running a suite again reproduces its
# p-values exactly -- which is what makes a campaign reproducible, and also why
# re-running one is no replication. `--skip=<n>` starts the run past the first n
# streams: `single`, `bits` and `reversed` take stream n+1, `interleaved`
# streams n+1 to n+streams, and `substreams` substreams n+1 to n+streams of
# stream 1. Advancing a stream is a jump-ahead, not a draw, so any n costs
# nothing; output that starts past everything an earlier campaign drew is
# disjoint from it. The log header and `summary.tsv` record n, and replay.jl
# reads it back so that its own streams start past the run's. `--skip=0` builds
# exactly what this script built before the option existed.

include(joinpath(@__DIR__, "..", "env.jl"))
ensure_checkout_env(@__DIR__)

using RandomDataStreams, Random, Printf, Dates

# The TestU01 layer is shared with the test suite, which is why it lives under
# `test/`: `Pkg.test()` has to be self-contained, and a script may reach
# anywhere in the checkout it belongs to.
include(joinpath(@__DIR__, "..", "..", "test", "tu01.jl"))
# cuRAND's XORWOW, for the same reason: the test suite checks it against cuRAND.
include(joinpath(@__DIR__, "..", "..", "test", "xorwow.jl"))
# Julia's own task streams, likewise: checked there against real tasks.
include(joinpath(@__DIR__, "..", "..", "test", "taskrng.jl"))
# The two defects of the package's own development, rebuilt as positive
# controls: checked there against what they were.
include(joinpath(@__DIR__, "..", "..", "test", "defects.jl"))
# The draw suites of the package's own generators, likewise: checked there.
include(joinpath(@__DIR__, "..", "..", "test", "draws.jl"))

assert_checkout(RandomDataStreams, @__DIR__)

include(joinpath(@__DIR__, "..", "provenance.jl"))
const PROV = provenance()

# Generators ------------------------------------------------------------------

# Seeds are expanded through splitmix64 from one fixed integer: a low-entropy
# state such as all-ones takes a while to mix and is a poor starting point for
# a battery, while a fixed integer keeps the runs reproducible.
seed_words(n::Int) = RandomDataStreams._splitmix_words(UInt64(12345), n)

# Every generator the package ships, each with the stream generator that
# produces it, so that all three suites cover the same set.
const GENERATOR_STREAMS = Pair{String,Any}[
    "MRG32k3a"        => MRG32k3aGen,
    "MRG63k3a"        => MRG63k3aGen,
    "Xoroshiro128p"   => () -> Xoroshiro128pGen(seed_words(2)),
    "Xoroshiro128ss"  => () -> Xoroshiro128ssGen(seed_words(2)),
    "Xoroshiro128pp"  => () -> Xoroshiro128ppGen(seed_words(2)),
    "Xoshiro256p"     => () -> Xoshiro256plusGen(seed_words(4)),
    "Xoshiro256ss"    => () -> Xoshiro256ssGen(seed_words(4)),
    "Xoshiro256pp"    => () -> Xoshiro256ppGen(seed_words(4)),
    "Xoshiro512p"     => () -> Xoshiro512pGen(seed_words(8)),
    "Xoshiro512ss"    => () -> Xoshiro512ssGen(seed_words(8)),
    "Xoshiro512pp"    => () -> Xoshiro512ppGen(seed_words(8)),
    "Philox4x32-10"   => PhiloxGen,
    "Philox4x64-10"   => Philox4x64Gen,
    "Threefry4x32-20" => Threefry4x32Gen,
    "Threefry4x64-20" => Threefry4x64Gen,
    "PCG64"           => () -> PCG64Gen(seed_words(2)),
    "PCG64DXSM"       => () -> PCG64DXSMGen(seed_words(2)),
]

# The same families seeded with an integer, through splitmix64 as the package's
# `Gen(seed)` does: root r >= 1 of the draw suites (test/draws.jl), whose root
# 0 is the stream generator above.
const SEEDED_STREAMS = Dict{String,Any}(
    "MRG32k3a"        => MRG32k3aGen,
    "MRG63k3a"        => MRG63k3aGen,
    "Xoroshiro128p"   => Xoroshiro128pGen,
    "Xoroshiro128ss"  => Xoroshiro128ssGen,
    "Xoroshiro128pp"  => Xoroshiro128ppGen,
    "Xoshiro256p"     => Xoshiro256plusGen,
    "Xoshiro256ss"    => Xoshiro256ssGen,
    "Xoshiro256pp"    => Xoshiro256ppGen,
    "Xoshiro512p"     => Xoshiro512pGen,
    "Xoshiro512ss"    => Xoshiro512ssGen,
    "Xoshiro512pp"    => Xoshiro512ppGen,
    "Philox4x32-10"   => PhiloxGen,
    "Philox4x64-10"   => Philox4x64Gen,
    "Threefry4x32-20" => Threefry4x32Gen,
    "Threefry4x64-20" => Threefry4x64Gen,
    "PCG64"           => PCG64Gen,
    "PCG64DXSM"       => PCG64DXSMGen,
)

"The draw suite `i` of the package's generator `name`: value i of each stream."
package_draws(name::String, i::Int) =
    StreamDrawsGen(GENERATOR_STREAMS[findfirst(p -> first(p) == name, GENERATOR_STREAMS)].second,
                   SEEDED_STREAMS[name], i)

# Generators the package does not ship, tested the same way. They are run by
# name and never by `all`, which keeps meaning the package's own, so that every
# `--generator=all` already documented still runs what it ran.
#
# XORWOW is cuRAND's default generator, with cuRAND's streams: seeds 0, 1, 2,
# ... for `single`, `bits` and `interleaved`, and the subsequences of seed 0 for
# `substreams` (test/xorwow.jl).
#
# The `-uniform` variants hand TestU01 cuRAND's single-precision uniform,
# `curand_uniform`, instead of `curand_uniform_double`: one word per value,
# rounded to 24 bits. Philox4x32-10 is cuRAND's Philox4_32_10 bit for bit, its
# first stream cuRAND's seed 0, so the pair separates what the conversion does
# to any generator from what it lets through of XORWOW.
#
# JuliaTasks are the streams Julia itself gives its tasks (`TaskLocalRNG`), with
# the derivation of Julia 1.10 or that of 1.11 and later (test/taskrng.jl), in
# two orders: tasks spawned one after the other (`sisters`), or the leaves of a
# divide-and-conquer (`tree`). Without a suffix the streams are the tasks of
# root seed 0, for `single` and `interleaved`. With `-draw<i>`, stream k is the
# i-th draw of every task of root seed k - 1, the points that vary the stream at
# a fixed position, for `single`: a flaw confined to the start of each task is
# invisible to `interleaved`, which keeps the same streams throughout.
#
# The last three are the defects SmallCrush caught during the package's
# development, rebuilt so that they can be run as positive controls
# (test/defects.jl). MRG32k3a-mantissa is MRG32k3a with the UInt64 path that
# 2fb68e1 removed, on the package's MRG32k3a streams; its `bits` are the words
# in halves, low half first, and its uniforms those halves times 2^-32.
# PCG64-pow2 and PCG64DXSM-pow2 jump 2^96 between streams and 2^64 between
# substreams instead of the package's odd distances, from the package's seed,
# so that their stream 1 is the package's.
#
# `<name>-draw<i>` are the draw suites of the package's own generators, for
# `single`: value i of the package's streams 1, 2, 3, ..., one new stream per
# value (test/draws.jl). Stream k of such a generator is root k - 1: root 0
# draws from the streams of every other suite, root r >= 1 from the family's
# stream generator seeded with r, so that `--skip=1024` replays on root 1024.
const EXTERNAL_STREAMS = Pair{String,Any}[
    "XORWOW"          => XORWOWGen,
    "XORWOW-uniform"  => () -> CurandUniformGen(XORWOWGen()),
    "Philox4x32-10-uniform" => () -> CurandUniformGen(PhiloxGen()),
    "JuliaTasks-1.10-sisters"       => () -> JuliaTasksGen(110, :sisters),
    "JuliaTasks-1.10-sisters-draw1" => () -> JuliaTaskDrawsGen(110, :sisters, 1),
    "JuliaTasks-1.10-sisters-draw2" => () -> JuliaTaskDrawsGen(110, :sisters, 2),
    "JuliaTasks-1.10-tree"          => () -> JuliaTasksGen(110, :tree),
    "JuliaTasks-1.10-tree-draw1"    => () -> JuliaTaskDrawsGen(110, :tree, 1),
    "JuliaTasks-1.10-tree-draw2"    => () -> JuliaTaskDrawsGen(110, :tree, 2),
    "JuliaTasks-1.11-sisters"       => () -> JuliaTasksGen(111, :sisters),
    "JuliaTasks-1.11-sisters-draw1" => () -> JuliaTaskDrawsGen(111, :sisters, 1),
    "JuliaTasks-1.11-sisters-draw2" => () -> JuliaTaskDrawsGen(111, :sisters, 2),
    "JuliaTasks-1.11-tree"          => () -> JuliaTasksGen(111, :tree),
    "JuliaTasks-1.11-tree-draw1"    => () -> JuliaTaskDrawsGen(111, :tree, 1),
    "JuliaTasks-1.11-tree-draw2"    => () -> JuliaTaskDrawsGen(111, :tree, 2),
    "MRG32k3a-mantissa" => MRG32k3aMantissaGen,
    "PCG64-pow2"        => () -> PCGPow2Gen{:xsl_rr}(seed_words(2)),
    "PCG64DXSM-pow2"    => () -> PCGPow2Gen{:dxsm}(seed_words(2)),
    "MRG32k3a-draw1"        => () -> package_draws("MRG32k3a", 1),
    "MRG32k3a-draw2"        => () -> package_draws("MRG32k3a", 2),
    "MRG63k3a-draw1"        => () -> package_draws("MRG63k3a", 1),
    "MRG63k3a-draw2"        => () -> package_draws("MRG63k3a", 2),
    "Xoroshiro128p-draw1"   => () -> package_draws("Xoroshiro128p", 1),
    "Xoroshiro128p-draw2"   => () -> package_draws("Xoroshiro128p", 2),
    "Xoroshiro128ss-draw1"  => () -> package_draws("Xoroshiro128ss", 1),
    "Xoroshiro128ss-draw2"  => () -> package_draws("Xoroshiro128ss", 2),
    "Xoroshiro128pp-draw1"  => () -> package_draws("Xoroshiro128pp", 1),
    "Xoroshiro128pp-draw2"  => () -> package_draws("Xoroshiro128pp", 2),
    "Xoshiro256p-draw1"     => () -> package_draws("Xoshiro256p", 1),
    "Xoshiro256p-draw2"     => () -> package_draws("Xoshiro256p", 2),
    "Xoshiro256ss-draw1"    => () -> package_draws("Xoshiro256ss", 1),
    "Xoshiro256ss-draw2"    => () -> package_draws("Xoshiro256ss", 2),
    "Xoshiro256pp-draw1"    => () -> package_draws("Xoshiro256pp", 1),
    "Xoshiro256pp-draw2"    => () -> package_draws("Xoshiro256pp", 2),
    "Xoshiro512p-draw1"     => () -> package_draws("Xoshiro512p", 1),
    "Xoshiro512p-draw2"     => () -> package_draws("Xoshiro512p", 2),
    "Xoshiro512ss-draw1"    => () -> package_draws("Xoshiro512ss", 1),
    "Xoshiro512ss-draw2"    => () -> package_draws("Xoshiro512ss", 2),
    "Xoshiro512pp-draw1"    => () -> package_draws("Xoshiro512pp", 1),
    "Xoshiro512pp-draw2"    => () -> package_draws("Xoshiro512pp", 2),
    "Philox4x32-10-draw1"   => () -> package_draws("Philox4x32-10", 1),
    "Philox4x32-10-draw2"   => () -> package_draws("Philox4x32-10", 2),
    "Philox4x64-10-draw1"   => () -> package_draws("Philox4x64-10", 1),
    "Philox4x64-10-draw2"   => () -> package_draws("Philox4x64-10", 2),
    "Threefry4x32-20-draw1" => () -> package_draws("Threefry4x32-20", 1),
    "Threefry4x32-20-draw2" => () -> package_draws("Threefry4x32-20", 2),
    "Threefry4x64-20-draw1" => () -> package_draws("Threefry4x64-20", 1),
    "Threefry4x64-20-draw2" => () -> package_draws("Threefry4x64-20", 2),
    "PCG64-draw1"           => () -> package_draws("PCG64", 1),
    "PCG64-draw2"           => () -> package_draws("PCG64", 2),
    "PCG64DXSM-draw1"       => () -> package_draws("PCG64DXSM", 1),
    "PCG64DXSM-draw2"       => () -> package_draws("PCG64DXSM", 2),
]

const GENERATORS = GENERATOR_STREAMS
const ALL_STREAMS = vcat(GENERATOR_STREAMS, EXTERNAL_STREAMS)

# Suites ----------------------------------------------------------------------
#
# single       the U(0,1) output, what the batteries were designed for
# interleaved  several streams round-robin, testing the streams against each
#              other rather than each on its own (L'Ecuyer et al. 2021, Sec. 6)
# substreams   the same, over the substreams of one stream instead: the other
#              of the paper's two constructions. For a counter-based generator
#              that is one key and consecutive values of the counter's high
#              half, which is how cuRAND hands out its Philox subsequences; for
#              MRG32k3a, substreams 2^76 apart, which are cuRAND's too
# bits         the UInt32 integer path, which the Crush batteries never see:
#              they examine the 30 most significant bits of the U(0,1) outputs
# reversed     the same words with their bit order reversed, so that a battery
#              of uniforms reads the low bits first: for a generator whose
#              UInt32 is the low half of a 64-bit output (the xoshiro and
#              xoroshiro ones), bit k of the output becomes bit 31 - k of the
#              word, and TestU01's uniform is that word over 2^32. This is how
#              Lemire and O'Neill (2019) make BigCrush fail the `+` scramblers,
#              whose lowest bits are linear. Run by name only: `all` predates it.

mutable struct RoundRobin{R}
    streams::Vector{R}
    s::Int
    c::Int
    per::Int
end

function (g::RoundRobin)()
    v = rand(g.streams[g.s], Float64)
    g.c += 1
    if g.c == g.per
        g.c = 0
        g.s = g.s == length(g.streams) ? 1 : g.s + 1
    end
    return v
end

# TestU01 calls back into Julia through a C function pointer, so the callback
# must be a Function whose return type infers to Float64 -- UInt32 for the bit
# path. The generator tables have an abstract element type, so everything below
# goes through a function barrier: called with a value of unknown type, these
# specialise on its runtime type and close over something concrete. Without the
# barrier the callback returns Any, which `TU01.Gen` refuses rather than letting
# it reach the C side and crash there.
_single_stream(rng) = () -> rand(rng, Float64)
_bit_stream(rng) = () -> rand(rng, UInt32)
_reversed_stream(rng) = () -> bitreverse(rand(rng, UInt32))
_interleaved(streams::Vector, per::Int) =
    let g = RoundRobin(streams, 1, 0, per)
        () -> g()
    end

stream_gen(name::String) =
    ALL_STREAMS[findfirst(p -> first(p) == name, ALL_STREAMS)].second()
make_rng(name::String) = next_stream!(stream_gen(name))

"""
    substreams_of(rng, n; skip = 0) -> Vector

`n` generators at the starts of substreams `skip + 1` to `skip + n` of the
stream `rng` is at, counting the one it is in as the first; `rng` itself is
left where it was.
"""
function substreams_of(rng, n::Int; skip::Int = 0)
    r = deepcopy(rng)
    for _ in 1:skip
        next_substream!(r)
    end
    out = [deepcopy(r)]
    for _ in 2:n
        next_substream!(r)
        push!(out, deepcopy(r))
    end
    return out
end

const SUITE_NAMES = ["single", "interleaved", "substreams", "bits", "reversed"]

"The suites whose closure returns a `UInt32`, which TestU01 takes as a bit generator."
wordwise(suite::AbstractString) = suite in ("bits", "reversed")

"The suites whose output interleaves several streams, and so has a shape."
shaped(suite::AbstractString) = suite in ("interleaved", "substreams")

"""
    source(suite, name, opts) -> Function

The Julia side of one run: the closure TestU01 will call, returning a `Float64`
in (0, 1), or a `UInt32` for the `bits` and `reversed` suites. `opts` needs
`streams`, `values` and `skip`. With `skip = 0` these are the streams every
campaign before `--skip` drew from.
"""
function source(suite::String, name::String, opts)
    suite == "substreams" &&
        return _interleaved(substreams_of(make_rng(name), opts.streams; skip = opts.skip), opts.values)
    g = stream_gen(name)
    for _ in 1:opts.skip
        next_stream!(g)
    end
    if suite == "single"
        return _single_stream(next_stream!(g))
    elseif suite == "interleaved"
        return _interleaved([next_stream!(g) for _ in 1:opts.streams], opts.values)
    elseif suite == "bits"
        return _bit_stream(next_stream!(g))
    elseif suite == "reversed"
        return _reversed_stream(next_stream!(g))
    end
    error("unknown suite: $suite")
end

"""
    build(suite, name, opts) -> TU01.Gen

The live TestU01 generator for one run. Free it with `TU01.free!`, or let
`TU01.withgen` do it: the library keeps exactly one at a time.
"""
build(suite::String, name::String, opts) =
    wordwise(suite) ? TU01.bitgen(source(suite, name, opts), name) :
                      TU01.Gen(source(suite, name, opts), name)

"""
    skip_line(suite, skip) -> String

The log header line recording `skip`. replay.jl writes the same line for its
own skip, and reads it back from a run's log with `log_skip`.
"""
skip_line(suite::AbstractString, skip::Integer) =
    string(suite == "substreams" ? "# substreams of stream 1 skipped" : "# streams skipped",
           " before building the generator: ", skip)

"""
    closure_unsupported(err) -> Bool

Whether `err` is the one platform failure that stops everything: the callback is
built with `@cfunction` over a closure, which needs an executable trampoline,
and Apple Silicon forbids memory that is both writable and executable. It is
caught at the real call rather than predicted by a probe -- a closure over a
constant compiles to a singleton, needs no trampoline, and succeeds on exactly
the platform where the real one fails.
"""
closure_unsupported(err) = occursin("closures are not supported", sprint(showerror, err))

"""
    corrected(battery, stats, log) -> Vector{TU01.Statistic}

`TU01.correct`, except that a log it cannot account for leaves the statistics
as TestU01 returned them, with a warning, rather than losing a battery that has
already run. Their p-values are in `pvalues.tsv` either way, and the correction
can be made afterwards.
"""
function corrected(battery::AbstractString, stats, log::AbstractString)
    try
        return TU01.correct(Symbol(battery), stats, log)
    catch err
        @warn "collision tests left uncorrected: classified on TestU01's p-values" exception = err
        return collect(stats)
    end
end

"""
    tsv(path, header)

Start the TSV file at `path` with its header, or check that the one already
there has the same columns: lines appended under an older header would be read
against the wrong ones.
"""
function tsv(path::AbstractString, header::AbstractString)
    if !isfile(path)
        open(io -> println(io, header), path, "w")
    elseif readline(path) != header
        error("$path was started by an older version of this script, with other " *
              "columns; give this run another --out")
    end
    return path
end

"""
    summary_skip_column(path, header, skip) -> Bool

Start the summary at `path` with `header`, whose last column is `skip`, and say
whether rows are to carry that column. A summary started before `--skip` existed
has no such column; rows without a skip keep being appended in its layout, as
they always were, and a run with one is refused there rather than recorded
where nothing would show it was not the run that directory already holds.
"""
function summary_skip_column(path::AbstractString, header::AbstractString, skip::Integer)
    if !isfile(path)
        open(io -> println(io, header), path, "w")
        return true
    end
    "skip" in split(readline(path), '\t') && return true
    skip == 0 && return false
    error("$path was started before --skip existed and has no column to record it; " *
          "give this run another --out")
end

# Each entry runs one battery over a live generator and returns its statistics.
# The bit-level batteries take the number of bits to consume, which is why they
# are given the options rather than the generator alone.
#
# Crush and BigCrush examine the 30 most significant bits of a U(0,1) output and
# were never meant for an integer stream; Rabbit and Alphabit are the batteries
# that were. They are worth running on any of the three suites -- unif01 extracts
# bits from a double as readily as from a word -- but the `bits` suite is where
# they answer a question nothing else here does.
const BATTERIES = Dict(
    "smallcrush" => ((g, o) -> TU01.smallcrush(g),     "minutes"),
    "crush"      => ((g, o) -> TU01.crush(g),          "a few hours"),
    "bigcrush"   => ((g, o) -> TU01.bigcrush(g),       "most of a day"),
    "alphabit"   => ((g, o) -> TU01.alphabit(g, o.bits), "under a minute at 2^30 bits"),
    "rabbit"     => ((g, o) -> TU01.rabbit(g, o.bits),   "about ten minutes at 2^30 bits"),
)

"Batteries that consume a fixed number of bits rather than running to a fixed size."
const BIT_BATTERIES = ("alphabit", "rabbit")

# Per-test reports are on for a validation run -- every test with its parameters
# and its p-value -- both because that is the canonical TestU01 artefact to
# archive and because it is what makes a battery running for hours observable:
# the log fills as the tests complete instead of staying empty until the end.
# `--quiet` leaves only the closing summary.

# Driver ----------------------------------------------------------------------

function parse_args(args)
    opts = (battery = "smallcrush", suite = "single", generator = "all",
            streams = 64, values = 1, skip = 0, bits = 2.0^30, out = "testu01-results",
            list = false, quiet = false)
    for a in args
        if a == "--list"
            opts = merge(opts, (list = true,))
        elseif a == "--quiet"
            opts = merge(opts, (quiet = true,))
        elseif startswith(a, "--")
            k, _, v = partition(a)
            k == "battery"   ? (opts = merge(opts, (battery = lowercase(v),))) :
            k == "suite"     ? (opts = merge(opts, (suite = lowercase(v),))) :
            k == "generator" ? (opts = merge(opts, (generator = v,))) :
            k == "streams"   ? (opts = merge(opts, (streams = parse(Int, v),))) :
            k == "values"    ? (opts = merge(opts, (values = parse(Int, v),))) :
            k == "skip"      ? (opts = merge(opts, (skip = parse(Int, v),))) :
            k == "bits"      ? (opts = merge(opts, (bits = parse(Float64, v),))) :
            k == "out"       ? (opts = merge(opts, (out = v,))) :
            error("unknown option: $a")
        else
            error("unexpected argument: $a")
        end
    end
    opts.skip >= 0 || error("--skip cannot be negative")
    haskey(BATTERIES, opts.battery) ||
        error("unknown battery: $(opts.battery) (have $(join(sort(collect(keys(BATTERIES))), ", ")))")
    opts.bits > 0 || error("--bits must be positive")
    opts.quiet && haskey(TU01.COLLISIONOVER, Symbol(opts.battery)) &&
        error("--quiet drops the per-test reports, and with them the collision counts " *
              "that $(opts.battery)'s statistics are corrected from")
    return opts
end

function partition(a)
    body = a[3:end]
    i = findfirst('=', body)
    i === nothing && error("option needs a value: $a")
    return body[1:i-1], '=', body[i+1:end]
end

function plan(opts)
    names = opts.generator == "all" ? first.(GENERATORS) : [opts.generator]
    for n in names
        any(p -> first(p) == n, ALL_STREAMS) || error("unknown generator: $n")
    end
    # `all` predates the substreams and reversed suites and still means the
    # three suites every campaign before them ran; those two are asked for by
    # name.
    suites = opts.suite == "all" ? ["single", "interleaved", "bits"] : [opts.suite]
    for s in suites
        s in SUITE_NAMES || error("unknown suite: $s (one of $(join(SUITE_NAMES, ", ")), or all)")
    end
    return [(n, s) for s in suites for n in names]
end

function main(args)
    opts = parse_args(args)
    runs = plan(opts)
    battery, duration = BATTERIES[opts.battery]

    println("TestU01 validation -- ", opts.battery)
    println("Julia ", VERSION, ", ", Sys.CPU_NAME, ", ", Sys.MACHINE)
    println(provenance_line(PROV))
    println(length(runs), " run(s), each taking ", duration, " for this battery")
    opts.battery in BIT_BATTERIES && @printf("%.0f bits per run (--bits)\n", opts.bits)
    opts.skip > 0 && println(opts.skip, " stream(s) skipped first (--skip), ",
                             "substreams in the substreams suite")
    println()
    for (n, s) in runs
        @printf("  %-16s %s\n", n, s)
    end
    if opts.list
        println("\n--list given, nothing run.")
        return
    end

    mkpath(opts.out)
    index = joinpath(opts.out, "summary.tsv")
    with_skip = summary_skip_column(index,
        "timestamp\tbattery\tsuite\tgenerator\tseconds\tlog\tjulia\tcpu\t" *
        "commit\tdirty\tpkgversion\tstreams\tvalues\tbits\tstatistics\tsuspect\tfailed\tminp\tskip",
        opts.skip)
    # One line per statistic, for every run in this directory: the exact
    # p-values, which the printed report only ever shows in its own formatting
    # ("eps", "1 -  3.0e-9"). Classifying against 1e-10 is not something to do
    # on text. `p` is TestU01's; `corrected`, last so that the other columns
    # keep their places, is the p-value `class` was decided on where there is
    # one, and empty elsewhere.
    pvals = tsv(joinpath(opts.out, "pvalues.tsv"),
                "timestamp\tbattery\tsuite\tgenerator\tindex\tname\tp\tclass\tlog\tcorrected")

    println()
    for (name, suite) in runs
        stamp = Dates.format(now(), "yyyymmdd-HHMMSS")
        log = joinpath(opts.out, "$(opts.battery)-$(suite)-$(replace(name, r"[^\w]" => "_"))-$stamp.log")
        @printf("--> %-16s %-12s -> %s\n", name, suite, log)
        flush(stdout)

        gen = try
            build(suite, name, opts)
        catch err
            if closure_unsupported(err)
                println("\nThis platform cannot build a C callback from a closure,")
                println("which TestU01 needs to call back into Julia. Nothing can run here.")
                exit(1)
            end
            println("    SKIPPED: ", sprint(showerror, err))
            continue
        end

        stats = TU01.Statistic[]
        elapsed = TU01.withgen(gen) do g
            open(log, "w") do io
                println(io, "# ", opts.battery, " / ", suite, " / ", name)
                println(io, "# Julia ", VERSION, ", ", Sys.CPU_NAME, ", ", Sys.MACHINE)
                println(io, "# ", provenance_line(PROV))
                println(io, "# started ", now())
                shaped(suite) &&
                    println(io, "# ", opts.streams, " streams, ", opts.values, " value(s) each, round-robin")
                suite == "substreams" &&
                    println(io, "# the streams are substreams ", opts.skip + 1, " to ",
                            opts.skip + opts.streams, " of stream 1")
                # Only when there is something to say, so that a run without
                # --skip writes the header it always wrote.
                opts.skip > 0 && println(io, skip_line(suite, opts.skip))
                # A replay of a bit-level battery has to consume the same number
                # of bits, so the run records it where replay.jl can read it.
                opts.battery in BIT_BATTERIES &&
                    @printf(io, "# bits = %.0f\n", opts.bits)
                flush(io)
                # TestU01 writes its report from C. Redirecting the descriptor is
                # not enough on its own: C stdout is block-buffered when it is not
                # a terminal, so without the fflush the report is still in the C
                # buffer when the descriptor is restored and lands on the console
                # instead of in the log.
                @elapsed redirect_stdout(io) do
                    try
                        TU01.line_buffer_stdout()
                        TU01.verbose!(!opts.quiet)
                        stats = battery(g, opts)
                    finally
                        TU01.flush_c_stdout()
                    end
                end
            end
        end

        # The log is closed, and holds the counts the correction needs.
        stats = corrected(opts.battery, stats, log)
        bad = TU01.suspects(stats)
        failed = TU01.failures(stats)
        # What TestU01's own p-values single out, for the console to say when
        # the correction changed it.
        bad_testu01 = count(s -> TU01.classify(s.p) !== :pass, stats)
        # How far the most extreme statistic sits from the middle: min(p, 1-p)
        # over the run, so one number says whether anything happened at all.
        extreme = isempty(stats) ? NaN : minimum(s -> min(TU01.pvalue(s), 1 - TU01.pvalue(s)), stats)

        open(pvals, "a") do io
            for st in stats
                println(io, join((now(), opts.battery, suite, name, st.index, st.name,
                                  st.p, TU01.classify(st), basename(log),
                                  something(st.corrected, "")), '\t'))
            end
        end
        open(index, "a") do io
            row = (now(), opts.battery, suite, name, round(elapsed, digits = 1),
                   log, VERSION, Sys.CPU_NAME, PROV.commit, PROV.dirty,
                   PROV.version,
                   shaped(suite) ? opts.streams : "",
                   shaped(suite) ? opts.values : "",
                   opts.battery in BIT_BATTERIES ? @sprintf("%.0f", opts.bits) : "",
                   length(stats), length(bad), length(failed), extreme)
            println(io, join(with_skip ? (row..., opts.skip) : row, '\t'))
        end

        @printf("    done in %.1f s -- %d statistics, ", elapsed, length(stats))
        if !isempty(failed)
            @printf("%d FAILED outright, %d singled out\n", length(failed), length(bad))
        elseif !isempty(bad)
            @printf("%d singled out (replay them: they are what replay.jl is for)\n", length(bad))
        else
            println("none singled out")
        end
        bad_testu01 == length(bad) ||
            @printf("    (%d on TestU01's own p-values, before the collision tests are corrected)\n", bad_testu01)
    end

    println("\nSummary index: ", index)
    println("Every p-value:  ", pvals)
    println()
    println("A statistic outside [1e-3, 1-1e-3] is *suspect*, which is a printing")
    println("threshold and not a verdict: replay it with replay.jl before calling it")
    println("anything. One outside [1e-10, 1-1e-10] is a failure outright. The test")
    println("numbers replay.jl needs are in the log's closing summary; the p-values")
    println("themselves are in pvalues.tsv, exactly as the library computed them.")
    haskey(TU01.COLLISIONOVER, Symbol(opts.battery)) && println(
        "The collision statistics are classified on their corrected p-values,\n" *
        "in its last column; the log's summary lists them on TestU01's.")
end

# Run the driver only when this file is the program. campaign.jl invokes it as
# a script, exactly as before; replay.jl includes it for the generator table,
# the suites and the TestU01 plumbing, and must not trigger a battery by doing
# so.
if abspath(PROGRAM_FILE) == @__FILE__
    main(ARGS)
end
