---
title: 'RandomDataStreams.jl: streams and substreams for Julia random number generators'
tags:
  - Julia
  - random number generation
  - simulation
  - common random numbers
  - variance reduction
authors:
  - name: Fabian Bastin
    orcid: 0000-0000-0000-0000        # TODO
    affiliation: 1
  # TODO: confirm co-authors, in particular the original author of the package
affiliations:
  - name: Département d'informatique et de recherche opérationnelle, Université de Montréal, Canada
    index: 1
date: 30 October 2026
bibliography: paper.bib
---

# Summary

Stochastic simulation rarely needs one stream of random numbers. The
variance-reduction techniques it relies on — common random numbers, antithetic
variates, randomized quasi-Monte Carlo — need many, each reproducible on its own
and provably disjoint from the others, and variate transforms that keep the
coupling between them. `RandomDataStreams.jl` provides the stream and substream
object model of L'Ecuyer et al. [@lecuyer:2002] for Julia, applied uniformly to
four families of generator: the combined multiple recursive generators MRG32k3a
and MRG63k3a, the F2-linear xoshiro and xoroshiro families [@blackman:2021], PCG
[@oneill:2014], and the counter-based generators Philox and Threefry
[@salmon:2011].

Every generator answers to the same calls — `next_stream!`, `next_substream!`,
`reset_substream!`, `reset_stream!`, `advance_state!`, `get_state`,
`set_state!` — with the same meanings, so code written against the abstract
interface never names a family.

# Statement of need

Common random numbers — driving two competing system designs with the same
randomness, so that the difference between them is not swamped by the difference
between their random inputs — requires that each source of randomness in a model
have its own sequence, disjoint from the others and rewindable independently of
them. None of that follows from seeding.

Seeding two generators differently makes them unlikely to collide, which is a
birthday-problem estimate rather than a guarantee, and it gives no way to rewind
one source of randomness while leaving the others in place — precisely what is
needed when a model variant consumes a different amount of randomness than the
variant it is compared against. The model of L'Ecuyer et al. [@lecuyer:2002]
answers both: streams are separated by jumps too large to overlap in any
feasible run, and substream boundaries are anchored, so returning to the start
of a substream lands in the same place however much of it was consumed.

Julia's standard library offers no such abstraction, and neither does its
package ecosystem (see *State of the field*). A simulation practitioner moving
to Julia from SSJ, Arena or Simio therefore loses the stream model that the
simulation literature has assumed since 2002 — and gains no replacement.

<!-- cuRAND: checked at 833ca9b (Philox) and 73e0f07 (MRG32k3a), against cuRAND 10.4 (CUDA 13.4) -->
Counter-based generators add a property no recurrence-based generator has: a
draw is a keyed bijection of its index, so replicate $i$ of stream $s$ can be
computed without replaying anything before it. That is what allows a GPU kernel
or a remote worker to reproduce a stream it was assigned, holding no state and
communicating with nothing. Through a CUDA extension, the counter-based
generators fill GPU arrays with the values the CPU would draw, bit for bit, and
`PhiloxRNG` and `MRG32k3a` reproduce cuRAND's Philox4_32_10 and MRG32k3a
streams word for word [@nvidia:curand], so a model whose GPU kernels draw from
cuRAND can be checked on the CPU. `RandomDataStreams.jl` places both kinds of
generator behind the same interface, so a model written against it can move
between them without changing a line.

# State of the field

Julia's package ecosystem already offers a wide selection of random number
generators, most of them collected under the `JuliaRandom` organisation:
`RandomNumbers.jl` [@sunoru:2019] gathers PCG, several members of the xorshift
family and MT19937 behind a common `AbstractRNG` interface; `Random123.jl`
provides the counter-based generators of Salmon et al. [@salmon:2011];
`StableRNGs.jl` supplies a Lehmer generator whose stream is stable across Julia
releases; `VSL.jl` binds Intel's Vector Statistics Library. These packages are
mature, registered and widely used, and none of them addresses the problem this
package exists for.

No package in the organisation implements streams or substreams in the sense of
L'Ecuyer et al. [@lecuyer:2002]. As of `RandomNumbers.jl` v1.6.0 and
`Random123.jl` v1.7.1, the words *substream* and *jump* do not occur in either
source tree, and no operation partitions a generator's period into
non-overlapping, individually rewindable segments. Jump-ahead exists only for PCG, through `advance!`: the
xoshiro jump polynomials of Blackman and Vigna [@blackman:2021] are absent, as
is any skip-ahead for MT19937 or for the counter-based families, which expose
only `set_counter!`. The gap is not one of underlying capability: `VSL.jl` wraps a library providing `vslSkipAheadStream`
and `vslLeapfrogStream`, and binds neither. MRG32k3a [@lecuyer:2002], the
reference generator of the simulation literature and the generator whose object
model defines the stream abstraction, is absent throughout. (The "stable
streams" of `StableRNGs.jl` are unrelated: the term there means reproducibility
of one sequence across Julia versions.)

The one stream mechanism that is offered is the one L'Ecuyer et al.
[@lecuyer:2021] caution against. `RandomNumbers.jl` exposes PCG's
increment-based "stream variations", including `PCGStateUnique`, whose increment
is derived from the memory address of the generator object; two processes seeded
identically therefore produce different sequences. More generally, distinct
increments do not yield provably independent sequences: for a linear
congruential generator modulo $2^k$ with multiplier $a \equiv 1 \pmod 4$, the
sequences with increments $c_1$ and $c_2$ are translates of one another,
$t_n = s_n + h$, whenever $4 \mid (c_1 - c_2)$ — half of all pairs of odd
increments.

`RandomDataStreams.jl` supplies what is missing rather than another collection
of generators: the stream object model, the jump machinery each family requires,
and a test suite that exercises streams against each other rather than one at a
time. It builds on the ecosystem rather than replacing it: every generator is a
`Random.AbstractRNG`, accepted unchanged wherever Julia's own are. That
inter-stream testing is not incidental. It is what revealed that
power-of-two jump distances produce correlated PCG streams — each stream passes
SmallCrush alone, while sixty-four of them interleaved fail it with fourteen of
fifteen $p$-values at zero — a defect that cannot arise in a package with no
jump-based streams to test.

<!-- build vs. contribute: JOSS asks for it explicitly; authors to confirm the reasoning -->
It is a package of its own rather than a contribution to one of those above
because the stream model is an interface across families: added to
`RandomNumbers.jl` or to `Random123.jl`, it would cover that package's
generators only, and neither has MRG32k3a.

# Software design

The package rests on two abstract types: a stream, `AbstractStreamableRNG`, is
a `Random.AbstractRNG` that knows where its stream and its current substream
begin; a generator, `AbstractRNGStream`, is the factory that hands streams out.
Streams therefore share no state, and one per replication or per thread needs
no synchronisation. The factory is the one object not to share, which is why
`next_stream!(gen, n)` hands out $n$ streams at once.

Each family meets the same contract by its own means: matrix powers for the
MRGs, the jump polynomials of Blackman and Vigna [@blackman:2021] for xoshiro
and xoroshiro, the closed-form jump of the underlying linear congruential
generator for PCG, and, for the counter-based generators, one key per stream
and the high half of the counter for substreams. The unit of `advance_state!` is
one draw for every generator, in either direction. The code is generic wherever
the families allow it: the nine xoshiro and xoroshiro variants are one
parametric type, and Philox and Threefry, in both word sizes, another, so a new
counter-based generator supplies little more than its bijection.

Where a faster method and one that preserves the coupling between runs both
exist, the package takes the second. `randn` and `randexp` draw by inversion
rather than by the Ziggurat of Julia's standard library: a normal costs a few
nanoseconds more, but it is a monotone function of one uniform, whereas the
Ziggurat consumes a variable number of uniforms per variate and breaks the
alignment that common random numbers and antithetic variates depend on.
Likewise, every floating-point draw is an odd multiple of $2^{-p}$ in $(0, 1)$,
at the cost of one bit of resolution: inversion is finite for every draw, and
$1 - u$ is exact and is itself a possible draw.

GPU support is a package extension, loaded only with `CUDA.jl`. Its kernels
compute element $k$ of a fill with the same pure function the CPU tests check
against the stream object, using only operations that IEEE 754 rounds
correctly, so the draws are identical on both devices.

Correctness is pinned to independent references: the test vectors of Salmon et
al. [@salmon:2011] for Philox and Threefry, the C code published at
`xoshiro.di.unimi.it` for xoshiro and xoroshiro, and NumPy, whose
`default_rng()` is PCG64, for both PCG variants. Statistical testing calls
TestU01 [@lecuyer:2007] along three axes: a single stream; many streams
interleaved in round-robin — separate streams, or the substreams of one stream
as cuRAND hands them out — which tests the streams against each other, as WSC
2021 [@lecuyer:2021] calls for, and revealed the PCG defect above; and the
integer paths at bit level, which the $U(0,1)$ batteries never examine. The test
suite runs SmallCrush on all three axes; Crush and BigCrush run on demand,
through a campaign driver that runs the matrix as independent processes and
resumes where it left off.

# Research impact statement

<!-- TODO (authors): realized use first: publications, theses or projects that have used the package since 2018, and users outside the authors' groups. JOSS wants specific evidence here, not intentions. -->
`RandomDataStreams.jl` has been registered in Julia's General registry since
August 2026, in four versions so far, the latest 0.4.1. Its test suites are the
instrument of a companion paper on testing multiple-stream generators, in
preparation for the Winter Simulation Conference 2027.

<!-- measured at 2b485cd (v0.3.0), a869931 (three more interleaved shapes) and 638e13c (substreams); v0.4.0 leaves the uniforms unchanged -->
BigCrush has run 105 times: on a single stream for each of the seventeen
generators; on interleaved streams for each of them, in four shapes from 16
streams of eight values each to 1024 streams of one; and on interleaved
substreams for the four counter-based generators and MRG32k3a, in the same four
shapes. With Alphabit and Rabbit over $2^{30}$ bits on the integer paths, that
is 17,769 statistics. None fell outside $[10^{-10}, 1 - 10^{-10}]$, the usual
threshold for a clear failure. Thirty-two fell outside $[0.001, 0.999]$ once
the flaw below is corrected (forty without the correction), against about 35.5
expected by chance. None persisted when replayed on output disjoint from the
original. The package documentation gives, for each campaign, the commit it ran
at, the commands that reproduce it, and the results of every run.

<!-- measured at 405fe65 (BigCrush) and c3fd287 (Crush, Rabbit); each correction fixed before computing, applied to the campaigns above -->
The campaigns also exposed a flaw in TestU01 itself. Its CollisionOver tests
on small alphabets compare a count of collisions among overlapping tuples with
a Poisson law, but such collisions come in clumps: on TestU01's own AES, with no
Julia code involved, the variance at alphabet size 4 is 1.76 times the Poisson
value (95% interval [1.50, 2.10]), and the two tests concerned flag a perfect
generator about 1.7% of the time rather than 0.2%. Rabbit's overlapping bit
strings are the extreme case, at 2.78 times (predicted: 3). A compound Poisson
law with clumps of geometric length brings these p-values back to uniform
(Kolmogorov–Smirnov $p = 0.76$ and 0.86, against 0.019 and $2 \times 10^{-7}$).

# AI usage disclosure

<!-- TODO (authors): a draft from the git history. Confirm every statement, name any other tool used (in particular before 29 August 2026, and in commits without a trailer), and say what you checked by hand; JOSS treats an incomplete disclosure as an ethical breach. -->
<!-- counted at 6b85f10: non-merge commits on master, and their Co-Authored-By trailers -->
Generative AI was used in developing the package and in writing this paper.
Since 29 August 2026, the authors have worked with Claude Code (Anthropic), with
the models Claude Opus 5, Claude Opus 5.5 and Claude Sonnet 5: 99 of the 165
non-merge commits on the main branch are marked as co-authored with one of
them, across source code, tests, documentation, campaign scripts and drafts
of this paper. The authors made the design decisions — the stream model,
inversion over the Ziggurat, and the campaign protocols, whose decision rules
were fixed before any statistic was computed — and reviewed every change before
it was merged. Correctness rests on checks that do not depend on the model:
outputs of independent implementations, continuous integration on Linux, macOS
and Windows, and the statistical batteries.

# Acknowledgements

<!-- TODO -->

# References
