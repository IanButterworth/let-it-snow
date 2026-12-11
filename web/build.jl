# Builds the web page into web/dist: julia +1.13 --project=web web/build.jl
using Random, WasmTarget

const HERE = @__DIR__
const DIST = joinpath(HERE, "dist")
script = read(joinpath(HERE, "..", "snow.jl"), String)

# Replaces text that must be in the script exactly n times, so a change there can't go unnoticed.
function patch(s, (old, new)::Pair; n=1)
    found = length(collect(eachmatch(old isa Regex ? old : Regex("\\Q$old\\E"), s)))
    found == n || error("expected $n of $(repr(old)) in snow.jl, found $found")
    return replace(s, old => new)
end
between(a, b) = Regex("(?s)\\Q$a\\E.*?(?=\\Q$b\\E)")

drawing = script[findfirst("# ---- Math helpers ----", script)[1]:findfirst("# ---- Sixel palette ----", script)[1]-1]
const USING = "using ColorTypes, ColorVectorSpace, Random\n"

# ---- The world, made here by the script's own code ----

native = Module(:Native)
Base.include_string(native, USING * "using Base.Threads: @threads, @spawn, nthreads\n" * drawing)
renderer = Base.invokelatest(native.Renderer, 64, 36)

function write_world(io, r)
    w = r.world
    hm = [t[1] for t in w.terrain]
    lo, hi = extrema(hm)
    lights = [(k, l) for (k, ls) in sort!(collect(w.lights); by=first) for l in ls]
    fl = r.flakes
    write(io, Int32[length(w.objs), length(lights), length(w.stars), length(fl.x)], Float32[lo, hi])
    for o in w.objs
        write(io, Float32[o.x, o.y, o.z, o.h], Int32[Int(o.kind), o.seed, o.flag])
    end
    for (k, (lx, ly, c, ph)) in lights
        write(io, Int32(k), Float32[lx, ly, c.r, c.g, c.b, ph])
    end
    foreach(s -> write(io, collect(s)), w.stars)
    write(io, fl.x, fl.y, fl.z, fl.size, fl.phase)

    q = round.(UInt16, (hm .- lo) ./ (hi - lo) .* 65535)
    d = copy(q)
    d[2:end, :] .= q[2:end, :] .- q[1:end-1, :]
    write(io, d .% UInt8, (d .>> 8) .% UInt8)
    # Work shadow and ambient occlusion back out of the colors, which are mixed from both.
    N = size(hm, 1)
    shadow = Matrix{UInt8}(undef, N, N); ao = similar(shadow)
    M = native.MOON
    for j in 1:N, i in 1:N
        _, red, green, _, nx, nz = w.terrain[i, j]
        ny = sqrt(max(0f0, 1 - nx^2 - nz^2))
        # red = 0.20A + 1.05D and green = 0.25A + 1.08D
        A = (1.08f0 * red - 1.05f0 * green) / (0.20f0 * 1.08f0 - 0.25f0 * 1.05f0)
        D = (red - 0.20f0 * A) / 1.05f0
        a = A / (0.55f0 + 0.45f0 * ny)
        ndl = max(0f0, nx * M[1] + ny * M[2] + nz * M[3])
        ao[i, j] = round(UInt8, 255 * clamp(a, 0, 1))
        shadow[i, j] = round(UInt8, 255 * clamp(D / max(a * ndl, 1f-4), 0, 1))
    end
    write(io, shadow, ao)
end

rm(DIST; force=true, recursive=true)
mkpath(DIST)
data = sprint(io -> Base.invokelatest(write_world, io, renderer))
write(joinpath(DIST, "world.bin"), data)
run(`gzip -9 -f -n $(joinpath(DIST, "world.bin"))`)

# ---- The program ----

src = drawing
src = patch(src, between("mutable struct Renderer", "@inline ground_height") => "include(\"renderer.jl\")\n\n")
src = patch(src, between("function build_world(seed::Int)", "# Half the width of a tree") => "")
src = src[1:findfirst("# ---- Post-processing ----", src)[1]-1]
src = patch(src, "terrain::Matrix{NTuple{6,Float32}}" => "terrain::LinMat{NTuple{6,Float32}}")
src = patch(src, "lights::Dict{Int,Vector{Light}}" => "lights::Vector{Vector{Light}}")
# The middle of the picture may be outside a strip.
src = patch(src, "u = (sx - r.W / 2f0) / cam.f" => "u = (sx - r.mid) / cam.f")
src = patch(src, "return r.W / 2f0 + xc * s" => "return r.mid + xc * s")
src = patch(src, "(zc + rad) * (r.W / 2f0) / cam.f" => "(zc + rad) * (r.full / 2f0) / cam.f")
src = patch(src, "edge = (r.W / 2f0) / cam.f" => "edge = (r.full / 2f0) / cam.f")
# Blend the four samples a number at a time, as a tuple would be allocated on the heap.
src = patch(src, "sample_wrapped(m::Matrix, x" => "sample_wrapped(m::LinMat, x")
src = patch(src, "@inbounds a, b, c, d = m[i0, j0], m[i1, j0], m[i0, j1], m[i1, j1]" =>
                 "pa, pb, pc, pd = addr(m, i0, j0), addr(m, i1, j0), addr(m, i0, j1), addr(m, i1, j1)")
src = patch(src, "return @. a * ((1f0 - fx) * (1f0 - fz)) + b * (fx * (1f0 - fz)) + c * ((1f0 - fx) * fz) + d * (fx * fz)" =>
                 "wa = (1f0 - fx) * (1f0 - fz); wb = fx * (1f0 - fz); wc = (1f0 - fx) * fz; wd = fx * fz
    mix(k) = load32(pa, k) * wa + load32(pb, k) * wb + load32(pc, k) * wc + load32(pd, k) * wd
    return (mix(0), mix(1), mix(2), mix(3), mix(4), mix(5))")
# Less work per pixel, for the same picture:
# - The aurora is blurred sideways, so look for it in every eighth column, in longer steps.
src = patch(src, "        find_aurora!(r, col, dx, dz, t)\n" =>
                 "        col % 8 == 1 ? find_aurora!(r, col, dx, dz, t) : copy_aurora!(r, col)\n")
src = patch(src, "s2 = sd + 0.005f0 + 0.007f0 * sd" => "s2 = sd + 0.01f0 + 0.014f0 * sd")
src = patch(src, "g = clamp(el / 0.7f0, 0f0, 1f0)^0.55f0" => "g = sky_shade(v * inv)")
src = patch(src, "            el = asin(clamp(v * inv, -1f0, 1f0))\n" => "")
# - Look up sines.
src = patch(src, r"@inline path_x\(z::Float32\) = .*\n.*\n" => "include(\"tables.jl\")\n")
src = patch(src, "0.6f0 * sin(t * 0.5f0 + ph)" => "0.6f0 * quick_sin(t * 0.5f0 + ph)")
src = patch(src, "0.4f0 * sin(t * 1.3f0 + 2f0 * ph)" => "0.4f0 * quick_sin(t * 1.3f0 + 2f0 * ph)")
# - Sample the ground's color only where it shows.
src = patch(src, "h, red, green, blue, nx, nz = sample_wrapped(tm, wx, wz)" => "h = sample_height(tm, wx, wz)")
src = patch(src, "c = RGBf(red, green, blue)\n" => "_, red, green, blue, nx, nz = sample_wrapped(tm, wx, wz)\n                c = RGBf(red, green, blue)\n")
# - Skip columns that a lantern's light can't reach, and rays that pass beside or above the headlight's beam.
src = patch(src, "        _, dx, dz = column_ray(r, col)\n        for row in 1:r.H\n            z = r.zb" =>
                 "        u, dx, dz = column_ray(r, col)\n        abs(xc - u * zc) < rad * sqrt(1f0 + u * u) || continue\n        for row in 1:r.H\n            z = r.zb")
src = patch(src, "        _, dx, dz = column_ray(r, col)\n        for row in 1:r.H\n            v = (cam.horizon - (row - 0.5f0)) / cam.f\n" =>
                 "        u, dx, dz = column_ray(r, col)\n        abs(u) < 0.5f0 || continue\n        for row in 1:r.H\n            v = (cam.horizon - (row - 0.5f0)) / cam.f\n            v < 1.1f0 * (0.2f0 + L.dy) + 0.05f0 || continue\n")

web = Module(:Web)
Base.include_string(web, "include(f) = Base.include(@__MODULE__, joinpath($(repr(HERE)), f)); " * USING *
                    "include(\"web.jl\")\n" * src * "\ninclude(\"frame.jl\")\n", "snow-web.jl")

E_(f, types...) = WasmTarget.Entry(f, types)
Base.invokelatest() do
    entries = [E_(web.reserve, Int32), E_(web.load_scene, Int32),
               E_(web.make_renderer, web.Scene, Int32, Int32, Int32, Int32),
               E_(web.resume!, web.Renderer, web.Renderer),
               E_(web.frame!, web.Renderer, Float64, Float64, Float64, Bool)]
    bytes = WasmTarget.compile(entries; config=WasmTarget.Config(optimize=true, opt_level=:O3, exception_mode=:none))
    write(joinpath(DIST, "snow.wasm"), bytes)
end
foreach(f -> cp(joinpath(HERE, f), joinpath(DIST, f); force=true), ["index.html", "main.js", "worker.js"])
foreach(f -> println(rpad(f, 14), filesize(joinpath(DIST, f)) ÷ 1024, " KB"), readdir(DIST))
