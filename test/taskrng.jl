# Julia's own task streams ------------------------------------------------------
#
# Julia gives every task its own xoshiro256++ state (`TaskLocalRNG`), derived
# from its parent's when the task is created, by `jl_rng_split` in src/task.c.
# That derivation is the stream mechanism of every parallel Julia program that
# calls `rand()` without a generator of its own. It is not part of this package
# and the package does not use it: it is here so that the TestU01 harness can
# test it, the way XORWOW is here for cuRAND's streams.
#
# There are two derivations. Both read the parent's fifth word, an LCG, and
# advance it one step in the parent and the child alike; neither changes the
# parent's four xoshiro words.
#
#   1.10   (1.10.0 to 1.10.14) the child gets parent + h_i(x), h_i a
#          PCG-RXS-M-XS output of the LCG word x: an additive derivation.
#   1.11   (1.11.0 to at least 1.13.5) the child gets a non-linear bijection of
#          parent and x. PR #53408, after a linear relation between tasks was
#          reported (Discourse, "Linear relationship between Xoshiro tasks",
#          February 2024); not backported to 1.10.
#
# Additive derivation means that the four leaves of any two-level subtree of a
# divide-and-conquer satisfy a + d = b + c, register by register, and their
# first draws nearly so: nine distinct values of r01 + r10 - r00 - r11 in
# thousands of seeds. From the second draw on, xoshiro's GF(2)-linear step has
# broken the relation, but not the flaw: BigCrush fails the second draws of a
# divide-and-conquer's tasks too (docs/src/validation.md).
#
# Two orders of tasks, from a root task after `Random.seed!(seed)`:
#
#   :sisters  a loop that spawns task after task, `for i in 1:n; @spawn ...`;
#             tasks in the order they are created
#   :tree     a divide-and-conquer: a task of depth d hands the left half to a
#             new task, does the right half itself, and draws once its forks
#             are done; leaves left to right, from a virtual depth of 48
#
# and two ways of making streams out of them:
#
#   JuliaTasksGen(v, shape)          next_stream! is the next task of root
#                                    seed 0, a stream like any other, for the
#                                    single and interleaved suites
#   JuliaTaskDrawsGen(v, shape, i)   stream k is draw i of every task of root
#                                    seed k - 1, in order: the points that vary
#                                    the stream at a fixed position (L'Ecuyer et
#                                    al. 2021, Sec. 5), for the single suite
#
# Floats and words are what a Julia program gets from `rand(Float64)` and
# `rand(UInt32)`: the top 53 and top 32 bits of the 64-bit draw, in both
# versions. runtests.jl checks all of it against real tasks of the running
# Julia, and against draws real tasks of 1.10.14 and 1.13.5 produced.

using Random
import RandomDataStreams: next_stream!

"rngState0 to rngState3, the xoshiro256++ words, and rngState4, the split LCG."
const TaskWords = NTuple{5,UInt64}

const _SPLIT_LCG = 0xd1342543de82ef95
const _SPLIT_A110 = (0xe5f8fa077b92a8a8, 0x7a0cd918958c124d, 0x86222f7d388588d4, 0xd30cbd35f2b64f52)
const _SPLIT_A111 = (0x214c146c88e47cb7, 0xa66d8cc21285aafa, 0x68c7ef2d7b1a54d4, 0xb053a7d7aa238c61)
const _SPLIT_M = (0xaef17502108ef2d9, 0xf34026eeb86766af, 0x38fd70ad58dd9fbb, 0x6677f9b93ab0c04d)

"The derivation the running Julia uses, as `task_split` names it."
const RUNNING_SPLIT = VERSION < v"1.11-" ? 110 : 111

"""
    task_split(s, v) -> (parent, child)

A task with words `s` creates a task, with the derivation of Julia 1.10
(`v = 110`) or 1.11 and later (`v = 111`).
"""
@inline function task_split(s::TaskWords, v::Int)
    x = s[5]
    x2 = x * _SPLIT_LCG + one(UInt64)
    c = ntuple(Val(4)) do i
        @inbounds if v == 110
            p = x + _SPLIT_A110[i]
            p ⊻= p >> ((p >> 59) + 5)
            p *= _SPLIT_M[i]
            p ⊻= p >> 43
            s[i] + p
        else
            q = s[i]
            w = x ⊻ _SPLIT_A111[i]
            q += w * (2q + one(UInt64))
            q ⊻= q >> ((q >> 59) + 5)
            q *= _SPLIT_M[i]
            q ⊻= q >> 43
            q
        end
    end
    return (s[1], s[2], s[3], s[4], x2), (c[1], c[2], c[3], c[4], x2)
end

"One draw of `rand(TaskLocalRNG(), UInt64)`: (words after, value)."
@inline function task_draw(s::TaskWords)
    s0, s1, s2, s3, s4 = s
    x = bitrotate(s0 + s3, 23) + s0
    t = s1 << 17
    s2 ⊻= s0; s3 ⊻= s1; s1 ⊻= s2; s0 ⊻= s3; s2 ⊻= t
    s3 = bitrotate(s3, 45)
    return (s0, s1, s2, s3, s4), x
end

"The words of a task after `Random.seed!(seed)`."
task_root(seed::Integer) = fetch(schedule(Task() do
    Random.seed!(seed)
    t = current_task()
    (t.rngState0, t.rngState1, t.rngState2, t.rngState3, t.rngState4)
end))

const TASK_TREE_DEPTH = 48

"Tasks of one root, in the order of `shape`; `next_task!` gives the next one's words."
mutable struct TaskOrder
    v::Int
    shape::Symbol
    root::TaskWords                       # :sisters, the spawning task
    stack::Vector{Tuple{TaskWords,Int}}   # :tree, the right halves still to do
end

function TaskOrder(v::Int, shape::Symbol, seed::Integer)
    v in (110, 111) || throw(ArgumentError("unknown derivation $v: 110 or 111"))
    shape in (:sisters, :tree) || throw(ArgumentError("unknown shape $shape: :sisters or :tree"))
    r = task_root(seed)
    stack = sizehint!(Tuple{TaskWords,Int}[(r, TASK_TREE_DEPTH)], TASK_TREE_DEPTH + 1)
    return TaskOrder(v, shape, r, stack)
end

@inline function next_task!(o::TaskOrder)
    if o.shape === :sisters
        o.root, c = task_split(o.root, o.v)
        return c
    end
    isempty(o.stack) && error("all 2^$TASK_TREE_DEPTH leaves of the tree are used")
    s, d = pop!(o.stack)
    while d > 0
        s, c = task_split(s, o.v)
        push!(o.stack, (s, d - 1))      # the parent goes on to the right half
        s, d = c, d - 1                 # after the left, its new task
    end
    return s
end

_task_float(x::UInt64) = (x >>> 11) * 0x1.0p-53
_task_word(x::UInt64) = (x >>> 32) % UInt32

"One task's own stream: what `rand()` gives inside it."
mutable struct JuliaTask <: AbstractRNG
    s::TaskWords
end
@inline function Random.rand(r::JuliaTask, ::Type{UInt64})
    r.s, x = task_draw(r.s)
    return x
end
@inline Random.rand(r::JuliaTask, ::Type{Float64}) = _task_float(rand(r, UInt64))
@inline Random.rand(r::JuliaTask, ::Type{UInt32}) = _task_word(rand(r, UInt64))

"The tasks of root seed 0 as streams, in the order of `shape`."
struct JuliaTasksGen
    order::TaskOrder
end
JuliaTasksGen(v::Int, shape::Symbol) = JuliaTasksGen(TaskOrder(v, shape, 0))
next_stream!(g::JuliaTasksGen) = JuliaTask(next_task!(g.order))

"Draw `i` of every task of one root, one task after the other."
struct JuliaTaskDraws <: AbstractRNG
    order::TaskOrder
    i::Int
end
@inline function Random.rand(r::JuliaTaskDraws, ::Type{UInt64})
    s = next_task!(r.order)
    x = zero(UInt64)
    for _ in 1:r.i
        s, x = task_draw(s)
    end
    return x
end
@inline Random.rand(r::JuliaTaskDraws, ::Type{Float64}) = _task_float(rand(r, UInt64))
@inline Random.rand(r::JuliaTaskDraws, ::Type{UInt32}) = _task_word(rand(r, UInt64))

"Streams of draw `i`, from root seeds 0, 1, 2, ..."
mutable struct JuliaTaskDrawsGen
    v::Int
    shape::Symbol
    i::Int
    seed::Int
end
JuliaTaskDrawsGen(v::Int, shape::Symbol, i::Int) =
    i >= 1 ? JuliaTaskDrawsGen(v, shape, i, 0) : throw(ArgumentError("draw $i: from 1"))
function next_stream!(g::JuliaTaskDrawsGen)
    r = JuliaTaskDraws(TaskOrder(g.v, g.shape, g.seed), g.i)
    g.seed += 1
    return r
end

# Real tasks, for the checks: the same orders, `m` draws per task.

"`n` tasks spawned one after the other by the root, each drawing `m` values."
real_sisters(seed, n, m) = fetch(schedule(Task() do
    Random.seed!(seed)
    reduce(vcat, [fetch(schedule(Task(() -> [rand(UInt64) for _ in 1:m]))) for _ in 1:n])
end))

"""
The first `n` leaves of the divide-and-conquer of depth `depth`, `m` draws
each. Halves that hold none of them are not done: they would only fork tasks
whose leaves come later.
"""
function real_tree(seed, n, m; depth = TASK_TREE_DEPTH)
    out = Vector{Vector{UInt64}}(undef, n)
    function work(d, lo)
        lo >= n && return
        if d == 0
            out[lo+1] = [rand(UInt64) for _ in 1:m]
        else
            t = schedule(Task(() -> work(d - 1, lo)))
            work(d - 1, lo + 2^(d - 1))
            wait(t)
        end
    end
    wait(schedule(Task(() -> (Random.seed!(seed); work(depth, 0)))))
    return reduce(vcat, out)
end

"The model's draws for the same: `m` per task, `n` tasks."
function model_tasks(v, shape, seed, n, m)
    o = TaskOrder(v, shape, seed)
    t = [JuliaTask(next_task!(o)) for _ in 1:n]
    return reduce(vcat, [[rand(r, UInt64) for _ in 1:m] for r in t])
end
