#!/usr/bin/env julia

# Campaign driver for the TestU01 batteries.
#
# `validate.jl` runs one battery, in this process, serially. That is the right
# shape for one generator and the wrong shape for a BigCrush sweep, which takes
# days to weeks: a single process means one crash loses everything in flight, no
# parallelism, and no way to stop and resume. This driver runs the matrix as
# independent OS processes, records what finished, and skips it on the next run.
#
#     julia scripts/testu01/campaign.jl --battery=bigcrush --calibrate
#     julia scripts/testu01/campaign.jl --battery=bigcrush --jobs=6
#     julia scripts/testu01/campaign.jl --status
#
# Options
#   --battery=<name>                      REQUIRED, no default; see BATTERIES
#   --bits-battery=<name>[,<name>]        what the bits suite runs
#                                         (default alphabit,rabbit)
#   --bits=<n>                            size for alphabit/rabbit
#   --suite=<suite>[,<suite>]|all         single, interleaved, substreams, bits,
#                                         reversed; default all, which is
#                                         single, interleaved and bits
#   --shapes=<s>x<v>[,<s>x<v>]            interleaved and substreams shapes: s
#                                         streams, v values from each in turn
#                                         (default 64x1)
#   --generator=<name>[,<name>]|all       default all, the package's own;
#                                         cuRAND's XORWOW, XORWOW-uniform,
#                                         Philox4x32-10-uniform, Julia's
#                                         task streams (JuliaTasks-...),
#                                         the development defects
#                                         (MRG32k3a-mantissa, PCG64-pow2,
#                                         PCG64DXSM-pow2) and the draw
#                                         suites (<name>-draw1, -draw2) by
#                                         name only
#   --skip=<n>                            start every job past the first n
#                                         streams (substreams for the
#                                         substreams suite); default 0. See
#                                         "Replicating" below
#   --jobs=<n>                            concurrent processes (default: cores/4)
#   --out=<dir>                           default testu01-results
#   --calibrate                           run ONE job, report its cost, exit
#   --status                              report progress and exit
#   --list                                print what remains and exit
#
# Resuming. `summary.tsv` in the output directory is the record of finished
# work: one line per (battery, suite, generator) that completed, and for the
# interleaved and substreams suites per shape. Re-running the same command skips those and does
# the rest. Interrupting loses only the jobs actually in flight.
#
# Replicating. The seeds are fixed, so the same command on another machine
# reproduces a campaign's p-values -- a check of the harness, not new evidence.
# `--skip=<n>` runs the same matrix on other streams: each job starts past the
# first n streams (validate.jl's --skip), so a campaign whose n clears every
# stream an earlier one and its replays drew from is an independent
# replication of it. A job's skip is part of what identifies it: the run
# directory of a job with a skip ends in `-skip<n>`, and `summary.tsv` records
# it, so the same --out can hold a campaign and its replication side by side.
#
# Stopping cleanly. `touch <out>/STOP` makes the driver stop launching new jobs
# and wait for the running ones -- the way to end a campaign without throwing
# away a battery that is twenty hours in. Ctrl-C does the same.
#
# TestU01 keeps global state in C and is not thread-safe, which is the other
# reason each job is its own process rather than a task.

using Printf, Dates

# Resolve the script environment once, here in the driver, before any job runs.
# The jobs do the same check and find it already done; without this first pass
# a cold start would have every one of them writing the same Manifest at once.
include(joinpath(@__DIR__, "..", "env.jl"))
ensure_checkout_env(@__DIR__)

include(joinpath(@__DIR__, "..", "provenance.jl"))
const PROV = provenance()

const HERE      = @__DIR__
const VALIDATE  = joinpath(HERE, "validate.jl")
const SUITES    = ["single", "interleaved", "substreams", "bits", "reversed"]
# What `all` means. It predates the substreams and reversed suites, and a
# results directory started with it must resume the same matrix, so those two
# are run only when named. `reversed` takes `--battery`, like `single`: its
# words, bit order reversed, are for a battery of uniforms (see validate.jl).
const ALL_SUITES = ["single", "interleaved", "bits"]
# The suites that interleave several streams, and so run once per shape.
const SHAPED_SUITES = ("interleaved", "substreams")
const BATTERIES = ["smallcrush", "crush", "bigcrush", "alphabit", "rabbit"]

"Batteries that take a size in bits, which is forwarded to the jobs."
const BIT_BATTERIES = ("alphabit", "rabbit")

# What the `bits` suite runs, which is not what the other two run.
#
# Crush and BigCrush examine the 30 most significant bits of a U(0,1) output and
# were never built for an integer stream; running one of them over the bit path
# was what we had before TestU01's own bit-level batteries were reachable. They
# are reachable now, so the bits leg of a campaign runs those instead, whatever
# `--battery` says for the other two suites. `--bits-battery` overrides it --
# passing the same name as `--battery` restores the old, uniform matrix.
const BITS_BATTERIES = ["alphabit", "rabbit"]

# The interleaved suite's shape: how many streams, and how many consecutive
# values each one gives before the next one's turn, as `<streams>x<values>`.
# This is validate.jl's default, and the only shape a campaign could run before
# --shapes existed, so a summary line that records no shape ran this one.
const DEFAULT_SHAPE = "64x1"

function parse_shapes(v)
    shapes = String.(split(v, ','))
    for h in shapes
        occursin(r"^[1-9][0-9]*x[1-9][0-9]*$", h) ||
            error("a shape is <streams>x<values>, as in 256x2: $h")
    end
    return shapes
end

"The streams and values of a shape, as validate.jl's options take them."
shape_parts(h) = split(h, 'x')

# The generator lists are `validate.jl`'s, read from it rather than duplicated,
# so that adding a generator there adds it to the campaign. `GENERATOR_STREAMS`
# is the package's own, what `all` means; `EXTERNAL_STREAMS` are run by name.
function generator_names(table = "GENERATOR_STREAMS")
    src = read(VALIDATE, String)
    block = match(Regex("const " * table * raw"\s*=\s*Pair\{String,Any\}\[(.*?)\n\]", "s"), src)
    block === nothing && error("cannot find the generator list $table in $VALIDATE")
    return [m.captures[1] for m in eachmatch(r"\"([^\"]+)\"\s*=>", block.captures[1])]
end

function parse_args(args)
    # No default battery. `include`ing this file, or running it with a stray
    # argument, must not start a two-week BigCrush sweep by accident -- which is
    # exactly what a default did once.
    opts = Dict{String,Any}("battery" => "", "suite" => "all",
                            "generator" => "all", "out" => "testu01-results",
                            "jobs" => max(1, Sys.CPU_THREADS ÷ 4), "bits" => "",
                            "bits-battery" => BITS_BATTERIES, "shapes" => [DEFAULT_SHAPE],
                            "skip" => 0,
                            "calibrate" => false, "status" => false, "list" => false)
    for a in args
        if a in ("--calibrate", "--status", "--list")
            opts[a[3:end]] = true
        elseif startswith(a, "--")
            i = findfirst('=', a)
            i === nothing && error("option needs a value: $a")
            k, v = a[3:i-1], a[i+1:end]
            haskey(opts, k) || error("unknown option: $a")
            opts[k] = k in ("jobs", "skip") ? parse(Int, v) :
                      k == "bits-battery" ? String.(split(v, ',')) :
                      k == "shapes" ? parse_shapes(v) : v
        else
            error("unexpected argument: $a")
        end
    end
    isempty(opts["battery"]) &&
        error("--battery is required: one of " * join(BATTERIES, ", "))
    opts["battery"] in BATTERIES || error("unknown battery: $(opts["battery"])")
    opts["skip"] >= 0 || error("--skip cannot be negative")
    for b in opts["bits-battery"]
        b in BATTERIES || error("unknown battery for the bits suite: $b")
    end
    return opts
end

# The matrix, and what is left of it -------------------------------------------

"""
    batteries_for(suite, opts) -> Vector{String}

The batteries a campaign runs on one suite: `--battery` for every suite but
`bits`, and `--bits-battery` for `bits` -- two batteries by default,
which is why the matrix is no longer one job per (suite, generator).
"""
batteries_for(suite, opts) =
    suite == "bits" ? opts["bits-battery"] : [opts["battery"]]

"The shapes a suite runs in: `--shapes` for the two interleaving ones, none for the others."
shapes_for(suite, opts) = suite in SHAPED_SUITES ? opts["shapes"] : [""]

# `all`, or a comma-separated list checked against what exists: a misspelt name
# must stop the campaign before it starts, not fail one job hours into it.
function selection(value, known, what; all = known)
    value == "all" && return all
    picked = String.(split(value, ','))
    for x in picked
        x in known || error("unknown $what: $x (one of $(join(known, ", ")))")
    end
    return picked
end

function matrix(opts)
    names  = selection(opts["generator"], vcat(generator_names(), generator_names("EXTERNAL_STREAMS")),
                       "generator"; all = generator_names())
    suites = opts["suite"] == "all" ? ALL_SUITES : selection(opts["suite"], SUITES, "suite")
    k = opts["skip"]
    return [(b, s, g, h, k) for s in suites for h in shapes_for(s, opts)
                            for g in names for b in batteries_for(s, opts)]
end

const Job = Tuple{String,String,String,String,Int}

# A job is (battery, suite, generator, shape, skip), the shape empty outside the
# interleaved and substreams suites. Both summary files name their columns in
# their first line, and the two keep them in different places: a column is
# found by its name. A line without streams and values predates --shapes and
# ran the default shape; one without a skip predates --skip and skipped none.
function job_key(fields, cols)::Job
    col(name) = (i = get(cols, name, 0); 1 <= i <= length(fields) ? String(fields[i]) : "")
    b, s, g = String(fields[2]), String(fields[3]), String(fields[4])
    k = something(tryparse(Int, col("skip")), 0)
    s in SHAPED_SUITES || return (b, s, g, "", k)
    st, va = col("streams"), col("values")
    return (b, s, g, isempty(st) || isempty(va) ? DEFAULT_SHAPE : "$(st)x$(va)", k)
end

# Where the two columns sat before the files were read by name; a summary with
# no header line at all is read this way.
const UNNAMED_COLUMNS = Dict("streams" => 12, "values" => 13)

"Finished jobs, from the consolidated index and from each job's own directory."
function finished(out)
    done = Set{Job}()
    for f in [joinpath(out, "summary.tsv");
              filter(isfile, [joinpath(root, "summary.tsv")
                              for (root, _, _) in walkdir(joinpath(out, "runs"), onerror = _ -> nothing)])]
        isfile(f) || continue
        cols = UNNAMED_COLUMNS
        for (i, line) in enumerate(eachline(f))
            fields = split(line, '\t')
            if i == 1 && startswith(line, "timestamp")
                cols = Dict(String(c) => j for (j, c) in enumerate(fields))
                continue
            end
            length(fields) >= 4 && push!(done, job_key(fields, cols))
        end
    end
    return done
end

function job_id(b, s, g, h, k)
    gen = replace(g, r"[^\w]" => "_")
    id = isempty(h) ? "$(b)-$(s)-$(gen)" : "$(b)-$(s)-$(h)-$(gen)"
    return k == 0 ? id : "$(id)-skip$(k)"
end

"One job as the logs and the status report show it."
function describe((b, s, g, h, k))
    line = @sprintf("%-9s %-17s %-16s", b, isempty(h) ? s : "$s $h", g)
    return k == 0 ? line : "$line skip $k"
end

# Running one job as its own process -------------------------------------------

function launch(job, opts)
    b, s, g, h, k = job
    dir = joinpath(opts["out"], "runs", job_id(b, s, g, h, k))
    mkpath(dir)
    cmd = `$(Base.julia_cmd()) --startup-file=no $VALIDATE
           --battery=$b --suite=$s --generator=$g --out=$dir`
    if !isempty(h)
        st, va = shape_parts(h)
        cmd = `$cmd --streams=$st --values=$va`
    end
    # Only when there is one, so that a job without a skip is the command it
    # always was.
    k == 0 || (cmd = `$cmd --skip=$k`)
    # The size only means anything to the bit-level batteries, and validate.jl
    # rejects an option it does not expect, so it is passed only when it applies.
    if !isempty(opts["bits"]) && b in BIT_BATTERIES
        cmd = `$cmd --bits=$(opts["bits"])`
    end
    io = open(joinpath(dir, "driver.log"), "a")
    println(io, "\n# launched ", now(), " by campaign.jl")
    flush(io)
    return (job = job, dir = dir, started = time(),
            proc = run(pipeline(cmd, stdout = io, stderr = io), wait = false), io = io)
end

function reap!(running, out, log, with_skip)
    still = similar(running, 0)
    for r in running
        if process_running(r.proc)
            push!(still, r)
            continue
        end
        close(r.io)
        b, s, g, h, k = r.job
        elapsed = time() - r.started
        okay = success(r.proc)
        note(log, string(describe(r.job), " ", okay ? "done" : failure(r.proc),
                         " in ", human(elapsed)))
        st, va = isempty(h) ? ("", "") : shape_parts(h)
        okay && open(joinpath(out, "summary.tsv"), "a") do io
            row = (now(), b, s, g, round(elapsed, digits = 1),
                   relpath(r.dir, out), VERSION, Sys.CPU_NAME,
                   PROV.commit, PROV.dirty, PROV.version, st, va)
            println(io, join(with_skip ? (row..., k) : row, '\t'))
        end
    end
    return still
end

"""
    summary_skip_column(path, header, skip) -> Bool

Start the index at `path` with `header`, whose last column is `skip`, and say
whether rows are to carry that column. An index started before `--skip` existed
has no such column: rows without a skip keep being appended in its layout, and
a campaign with one is refused there. validate.jl does the same with its own
summary.
"""
function summary_skip_column(path::AbstractString, header::AbstractString, skip::Integer)
    if !isfile(path)
        open(io -> println(io, header), path, "w")
        return true
    end
    "skip" in split(readline(path), '\t') && return true
    skip == 0 && return false
    error("$path was started before --skip existed and has no column to record it; " *
          "give this campaign another --out")
end

# Reporting --------------------------------------------------------------------

# A job killed by a signal has no exit code of its own -- the field reads 0 --
# so it is the signal that says what happened: SIGTERM from someone's `kill`,
# SIGKILL from the OOM killer, SIGSEGV from a crash in C.
const SIGNAL_NAMES = Dict(1 => "SIGHUP", 2 => "SIGINT", 6 => "SIGABRT", 9 => "SIGKILL",
                          11 => "SIGSEGV", 15 => "SIGTERM")

function failure(proc)
    proc.termsignal == 0 && return "FAILED (exit $(proc.exitcode))"
    return "FAILED (killed by $(get(SIGNAL_NAMES, proc.termsignal, "signal $(proc.termsignal)")))"
end

function human(seconds)
    seconds < 90 && return @sprintf("%.0f s", seconds)
    seconds < 5400 && return @sprintf("%.1f min", seconds / 60)
    seconds < 172800 && return @sprintf("%.1f h", seconds / 3600)
    return @sprintf("%.1f d", seconds / 86400)
end

function note(log, msg)
    line = string(Dates.format(now(), "yyyy-mm-dd HH:MM:SS"), "  ", msg)
    println(line); flush(stdout)
    open(io -> println(io, line), log, "a")
end

function status(opts)
    out = opts["out"]
    all = matrix(opts)
    done = finished(out)
    left = [j for j in all if j ∉ done]
    times = Float64[]
    idx = joinpath(out, "summary.tsv")
    if isfile(idx)
        for (i, line) in enumerate(eachline(idx))
            i == 1 && startswith(line, "timestamp") && continue
            f = split(line, '\t')
            length(f) >= 5 && push!(times, something(tryparse(Float64, f[5]), 0.0))
        end
    end
    @printf("%s: %d of %d done, %d remaining\n", out, length(all) - length(left),
            length(all), length(left))
    if !isempty(times)
        mean_t = sum(times) / length(times)
        @printf("mean completed job: %s   remaining at %d job(s) in parallel: about %s\n",
                human(mean_t), opts["jobs"], human(mean_t * length(left) / opts["jobs"]))
    end
    isempty(left) || println("\nremaining:")
    for j in left
        println("  ", rstrip(describe(j)))
    end
    isfile(joinpath(out, "STOP")) && println("\nSTOP file present: the driver will not start new jobs.")
end

# Every job of the matrix is in the index. run-campaign.sh's watchdog reads this
# file and leaves a finished campaign alone; without it, it started the driver
# every fifteen minutes until `stop`, only to hear there was nothing to do.
mark_done(out) = open(io -> println(io, now()), joinpath(out, "DONE"), "w")

# Main -------------------------------------------------------------------------

function main(args)
    opts = parse_args(args)
    out  = opts["out"]
    mkpath(out)
    log = joinpath(out, "campaign.log")
    index = joinpath(out, "summary.tsv")
    with_skip = summary_skip_column(index,
        "timestamp\tbattery\tsuite\tgenerator\tseconds\tdir\tjulia\tcpu\t" *
        "commit\tdirty\tpkgversion\tstreams\tvalues\tskip", opts["skip"])

    if opts["status"]
        status(opts); return
    end

    todo = [j for j in matrix(opts) if j ∉ finished(out)]
    if opts["list"]
        status(opts); return
    end
    if isempty(todo)
        mark_done(out)
        println("Nothing to do: every job in this matrix is already in $index.")
        return
    end
    rm(joinpath(out, "DONE"); force = true)      # stale if a job left the index since
    opts["calibrate"] && (todo = todo[1:1])

    warn_if_dirty(PROV)
    note(log, "campaign start: $(length(todo)) job(s), $(opts["jobs"]) at a time, " *
              "Julia $VERSION, $(Sys.CPU_NAME), $(Sys.CPU_THREADS) threads")
    note(log, provenance_line(PROV))
    opts["calibrate"] && note(log, "calibration: one job only, to measure before committing")
    opts["skip"] > 0 && note(log, "every job starts past the first $(opts["skip"]) stream(s) (--skip)")

    running = Any[]
    queue = copy(todo)
    stopfile = joinpath(out, "STOP")
    stopping = false
    Base.exit_on_sigint(false)

    try
        while !isempty(queue) || !isempty(running)
            if !stopping && isfile(stopfile)
                note(log, "STOP file seen: no new jobs, waiting for $(length(running)) in flight")
                stopping = true
            end
            while !stopping && !isempty(queue) && length(running) < opts["jobs"]
                job = popfirst!(queue)
                note(log, "start  " * describe(job))
                push!(running, launch(job, opts))
            end
            sleep(5)
            running = reap!(running, out, log, with_skip)
            stopping && isempty(running) && break
        end
    catch err
        err isa InterruptException || rethrow()
        note(log, "interrupted: waiting for $(length(running)) job(s) in flight; " *
                  "re-run the same command to resume")
        while !isempty(running)
            sleep(5)
            running = reap!(running, out, log, with_skip)
        end
    end

    note(log, "campaign end")
    all(j -> j ∈ finished(out), matrix(opts)) && mark_done(out)
    println()
    status(opts)
end

main(ARGS)
