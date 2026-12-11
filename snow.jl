import Pkg; Pkg.activate(temp=true)
Pkg.add(["Sixel", "ColorTypes"])

using Sixel, ColorTypes, Random
using REPL.Terminals: TTYTerminal, raw!
using Base.Threads: @threads, @spawn, nthreads

"""
    snow(; width=1280, height=720, fps=30, speed=7.0, fov=70, seed=2025)

A 3D journey through a moonlit winter valley, drawn in the terminal with Sixel graphics.

The train glides along a winding track through an endless (wrapping) valley:
- Heightmap terrain with moonlight, terrain self-shadowing and long tree shadows
- Thousands of snow-laden pines, some strung with twinkling lights
- A headlight beam lighting the snow, trees and falling flakes ahead
- Warm lanterns along the track that light up the snow around them
- Grazing deer, distant snowy mountain ranges, an aurora, moon and stars
- 3D snowfall that streams past the camera, with out-of-focus near flakes
- Distance fog, bloom, vignette

The up and down arrow keys change the train's speed, even into reverse, and `q` quits.

Run with threads for a smooth frame rate: `julia -t auto snow.jl`
"""
function snow(; width=1280, height=720, fps=30, speed=7.0, fov=70, seed=2025)
    if !Sixel.is_sixel_supported()
        @warn "Terminal doesn't support Sixel graphics. Try iTerm2, WezTerm, mlterm, or Windows Terminal."
    end
    nthreads() == 1 && @info "Tip: run with `julia -t auto snow.jl` for a smoother frame rate."

    print("Building the valley...")
    r = Renderer(width, height; fov, seed)
    enc = Sixel.JuliaSixelEncoder(fit_palette(r))
    io = IOBuffer()
    sixel_encode(io, r.img, enc)   # compile the encoder now rather than during the first frame
    take!(io)
    println(" done.")

    # Scripts exit on Ctrl+C by default, skipping the cleanup below.
    isinteractive() || Base.exit_on_sigint(false)
    writer = nothing
    frame = 0
    period = 1 / fps
    t0 = time()
    t_show = t0       # when the next frame goes on screen
    t_prev = t0
    dist = 0.0        # how far the train has gone
    v = Float64(speed)   # eases toward the speed set with the arrow keys
    work = period     # recent time to render and encode a frame
    fps_avg = Float64(fps)
    try
        read_keys!(true)
        # Switch to the alternate screen, so the user's screen comes back on exit. Clear it and hide the cursor.
        print("\e[?1049h\e[2J\e[H\e[?25l")
        while true
            keys = pressed_keys()
            any(in("q\x03"), keys) && break   # \x03 is Ctrl+C
            speed = clamp(speed + count("\e[A", keys) - count("\e[B", keys), -40, 40)   # up and down arrows
            # Each frame shows the scene at the moment it goes on screen. After a stall, skip to
            # the next slot there is time to make, so motion stays on the real timeline.
            while t_show < time() + work
                t_show += period
            end
            frame += 1
            t_start = time()
            dt = t_show - t_prev
            v += (speed - v) * (1 - exp(-3dt))
            dist += v * dt
            render_frame!(r, dist, t_show - t0, dt)
            print(io, "\e[H")
            sixel_encode(io, r.img, enc)
            print(io, "\n Frame $frame | $(round(fps_avg, digits=1)) fps | speed $(round(Int, speed)) | ↑↓ to change speed, q to quit \e[K")
            data = take!(io)
            work = 0.9 * work + 0.1 * (time() - t_start)
            wait_s = t_show - time()
            wait_s > 0 && sleep(wait_s)
            writer === nothing || wait(writer)
            writer = @spawn (write(stdout, data); flush(stdout))
            fps_avg = frame == 1 ? fps_avg : 0.9 * fps_avg + 0.1 / dt
            t_prev = t_show
        end
    catch e
        is_interrupt(e) || rethrow()
    finally
        # Another Ctrl+C must not cut the cleanup short, so it is held until the end, then ignored.
        try
            Base.disable_sigint() do
                # Let the last frame finish, end any open image, show the cursor and restore the screen.
                writer === nothing || try wait(writer) catch end
                print("\e\\\e[?25h\e[?1049l")
                flush(stdout)
                read_keys!(false)
            end
        catch e
            is_interrupt(e) || rethrow()
        end
    end
end

# Ctrl+C arrives as an InterruptException, or from Julia 1.15 as a cancellation request.
is_interrupt(e) = e isa InterruptException || (isdefined(Base, :CancellationRequest) && e isa Base.CancellationRequest)

# In raw mode each key, including Ctrl+C, arrives as it is pressed and doesn't print over the picture.
function read_keys!(on)
    stdin isa Base.TTY && stdout isa Base.TTY || return
    raw!(TTYTerminal("", stdin, stdout, stderr), on)
    if on
        Base.start_reading(stdin)
    else
        Base.stop_reading(stdin)
        pressed_keys()   # drop keys typed while it ran
    end
    return
end

pressed_keys() = bytesavailable(stdin) > 0 ? String(readavailable(stdin)) : ""

# ---- Math helpers ----

const WORLD = 1024             # the world wraps every WORLD units in x and z
const WF = Float32(WORLD)
const TAU = 2f0 * Float32(π)
const ZMAX = 520f0             # terrain draw distance
const ZOBJ = 320f0             # tree/object draw distance
const FOG = 0.0052f0
const FLAKE_R = 26f0           # snowflakes fill a box this far around the camera
const RGBf = RGB{Float32}

@inline smoothstep(e0, e1, x) = (t = clamp((x - e0) / (e1 - e0), 0f0, 1f0); t * t * (3f0 - 2f0 * t))
@inline wrapd(d::Float32) = d - WF * round(d / WF)
@inline wrapinto(v::Float32, lo::Float32, span::Float32) = v - span * floor((v - lo) / span)

@inline function hash3(a::Int, b::Int, c::Int)
    h = ((a * 0x27d4eb2d) ⊻ (b * 0x165667b1) ⊻ (c * 0x3c6ef372)) % UInt32
    h ⊻= h >> 16; h *= 0x7feb352d
    h ⊻= h >> 15; h *= 0x846ca68b
    h ⊻= h >> 16
    return h
end
@inline rand01(a::Int, b::Int, c::Int) = Float32(hash3(a, b, c) >> 8) * 5.9604645f-8

# Value noise; with a period it tiles so the world can wrap.
@inline function vnoise(x::Float32, y::Float32, seed::Int, period::Int=0)
    xf = floor(x); yf = floor(y)
    xi = unsafe_trunc(Int, xf); yi = unsafe_trunc(Int, yf)
    fx = x - xf; fy = y - yf
    ux = fx * fx * (3f0 - 2f0 * fx); uy = fy * fy * (3f0 - 2f0 * fy)
    wrap(i) = period > 0 ? mod(i, period) : i
    x0 = wrap(xi); x1 = wrap(xi + 1); y0 = wrap(yi); y1 = wrap(yi + 1)
    a = rand01(x0, y0, seed); b = rand01(x1, y0, seed)
    c = rand01(x0, y1, seed); d = rand01(x1, y1, seed)
    return a + (b - a) * ux + (c - a) * uy + (a - b - c + d) * ux * uy
end

function fbm_periodic(x::Float32, z::Float32, cells::Int, octaves::Int, seed::Int; ridged=false)
    s = 0f0; amp = 0.5f0; norm = 0f0
    for o in 0:octaves-1
        n = vnoise(x * cells, z * cells, seed + o, cells)
        ridged && (n = (1f0 - abs(2f0 * n - 1f0))^2)
        s += amp * n; norm += amp
        amp *= 0.5f0; cells *= 2
    end
    return s / norm
end

# The trail winds through the valley floor; both repeat every WORLD units.
@inline path_x(z::Float32) = 24f0 * sin(TAU * 2f0 * z / WF) + 11f0 * sin(TAU * 3f0 * z / WF + 1.3f0) +
                             4f0 * sin(TAU * 7f0 * z / WF + 0.4f0)
@inline path_base(z::Float32) = 3f0 * sin(TAU * 3f0 * z / WF) + 1.5f0 * sin(TAU * 8f0 * z / WF + 2f0)

# ---- World ----

@enum Kind TREE DEER LANTERN

struct Obj
    x::Float32; y::Float32; z::Float32
    h::Float32       # size in world units
    kind::Kind
    seed::Int
    flag::Bool       # tree: decorated, deer: faces right
end

const MOON_EL = 0.27f0
const MOON_AZ = 0.42f0
const MOON = (sin(MOON_AZ) * cos(MOON_EL), sin(MOON_EL), cos(MOON_AZ) * cos(MOON_EL))
# Two directions across the moon's disc, for its surface texture
const MOON_E1 = (cos(MOON_AZ), 0f0, -sin(MOON_AZ))
const MOON_E2 = (MOON[2] * MOON_E1[3], MOON[3] * MOON_E1[1] - MOON[1] * MOON_E1[3], -MOON[2] * MOON_E1[1])
const LIGHT_COLORS = (RGBf(1.0, 0.85, 0.35), RGBf(1.0, 0.22, 0.15), RGBf(0.3, 0.5, 1.0),
                      RGBf(1.0, 1.0, 0.95), RGBf(0.25, 1.0, 0.4))
const JULIA_COLORS = (RGBf(0.22, 0.596, 0.149), RGBf(0.796, 0.235, 0.2), RGBf(0.584, 0.345, 0.698),
                      RGBf(0.251, 0.388, 0.847))
const Light = Tuple{Float32,Float32,RGBf,Float32}   # offset across and up in tree heights, color, phase

struct World
    terrain::Matrix{NTuple{6,Float32}}   # height, r, g, b, normal x, normal z
    objs::Vector{Obj}
    buckets::Matrix{Vector{Int32}}       # object indices per 32x32 cell
    lights::Dict{Int,Vector{Light}}      # per decorated tree
    stars::Vector{NTuple{4,Float32}}
    lanterns::Vector{Int32}
end

# A giant decorated pine, alone in a clearing. The track heads straight for it, then bends past it.
const GIANT_X = 30f0
const GIANT_Z = 776f0
const GIANT_H = 42f0

const BUCKET = 32
const NB = WORLD ÷ BUCKET

# Bilinear sample of a map that wraps every WORLD units.
@inline function sample_wrapped(m::Matrix, x::Float32, z::Float32)
    xf = floor(x); zf = floor(z)
    fx = x - xf; fz = z - zf
    i0 = mod(unsafe_trunc(Int, xf), WORLD) + 1; j0 = mod(unsafe_trunc(Int, zf), WORLD) + 1
    i1 = i0 == WORLD ? 1 : i0 + 1; j1 = j0 == WORLD ? 1 : j0 + 1
    @inbounds a, b, c, d = m[i0, j0], m[i1, j0], m[i0, j1], m[i1, j1]
    return @. a * ((1f0 - fx) * (1f0 - fz)) + b * (fx * (1f0 - fz)) + c * ((1f0 - fx) * fz) + d * (fx * fz)
end

function build_world(seed::Int)
    N = WORLD
    hm = Matrix{Float32}(undef, N, N)
    @threads for j in 0:N-1
        z = Float32(j); px = path_x(z); pb = path_base(z)
        for i in 0:N-1
            x = Float32(i)
            n = fbm_periodic(x / WF, z / WF, 8, 5, seed)
            r = fbm_periodic(x / WF, z / WF, 4, 5, seed + 17; ridged=true)
            d = wrapd(x - px); ad = abs(d)
            valley = smoothstep(5f0, 45f0, ad)
            walls = 70f0 * (1f0 - exp(-(ad / 120f0)^2))
            hm[i+1, j+1] = pb + walls * (0.35f0 + 1.1f0 * r) + valley * (16f0 * n - 5f0) +
                           0.8f0 * (n - 0.5f0) - 0.35f0 * exp(-(d / 1.6f0)^2)
        end
    end

    rng = MersenneTwister(seed)
    objs = Obj[]
    lights = Dict{Int,Vector{Light}}()

    # Pines, thinned out near the trail, in clumps and above the tree line
    sp = 5
    for gz in 0:sp:N-1, gx in 0:sp:N-1
        x = Float32(gx + rand(rng) * sp); z = Float32(gz + rand(rng) * sp)
        d = abs(wrapd(x - path_x(z)))
        h = sample_wrapped(hm, x, z)
        clump = fbm_periodic(x / WF, z / WF, 16, 3, seed + 99)
        clearing = smoothstep(26f0, 44f0, hypot(wrapd(x - GIANT_X), wrapd(z - GIANT_Z)))
        p = smoothstep(6f0, 14f0, d) * (0.08f0 + 0.85f0 * smoothstep(0.38f0, 0.62f0, clump)) *
            smoothstep(95f0, 60f0, h - path_base(z)) * clearing
        rand(rng) < p || continue
        th = Float32(6 + 8 * rand(rng)^1.5)
        deco = d < 28 && rand(rng) < 0.07
        push!(objs, Obj(x, h - 0.25f0, z, th, TREE, rand(rng, 1:10^6), deco))
        deco || continue
        lights[length(objs)] = map(1:55) do _
            ly = Float32(0.14 + 0.8 * rand(rng))
            lx = Float32((2rand(rng) - 1) * tree_halfwidth(ly) * 0.85)
            (lx, ly, LIGHT_COLORS[rand(rng, 1:length(LIGHT_COLORS))], Float32(2π * rand(rng)))
        end
    end

    # Lanterns along the trail, alternating sides
    for k in 0:(N÷32 - 1)
        z = Float32(32k + 8)
        x = path_x(z) + (isodd(k) ? 2.6f0 : -2.6f0)
        push!(objs, Obj(x, sample_wrapped(hm, x, z), z, 2.4f0, LANTERN, k, false))
    end

    # Small groups of deer in the open snow
    for _ in 1:28
        z0 = Float32(rand(rng) * N)
        side = rand(rng, Bool) ? 1 : -1
        x0 = path_x(z0) + side * Float32(9 + 16 * rand(rng))
        facing = rand(rng, Bool)
        for _ in 1:rand(rng, 1:3)
            x = x0 + Float32(randn(rng) * 2); z = z0 + Float32(randn(rng) * 2)
            push!(objs, Obj(x, sample_wrapped(hm, x, z), z, Float32(0.9 + 0.2rand(rng)), DEER,
                            rand(rng, 1:10^6), xor(facing, rand(rng) < 0.2)))
        end
    end

    buckets = [Int32[] for _ in 1:NB, _ in 1:NB]
    for (k, o) in enumerate(objs)
        bi = mod(floor(Int, o.x), N) ÷ BUCKET + 1; bj = mod(floor(Int, o.z), N) ÷ BUCKET + 1
        push!(buckets[bi, bj], k)
    end

    # The giant tree goes last and stays out of the buckets. Its seed gives it seven tiers.
    push!(objs, Obj(GIANT_X, sample_wrapped(hm, GIANT_X, GIANT_Z) - 0.5f0, GIANT_Z, GIANT_H, TREE, 777_779, true))
    lights[length(objs)] = giant_lights()

    # Shadows: terrain self-shadowing by marching toward the moon, plus long tree shadows
    shadow = ones(Float32, N, N)
    tan_el = tan(MOON_EL)
    mx, mz = sin(MOON_AZ), cos(MOON_AZ)   # toward the moon, horizontally
    @threads for j in 0:N-1
        for i in 0:N-1
            h0 = hm[i+1, j+1] + 0.3f0
            s = 1f0
            t = 2f0
            while t < 260f0
                hy = sample_wrapped(hm, i + mx * t, j + mz * t)
                s = min(s, clamp((h0 + t * tan_el - hy) * 0.6f0 + 0.5f0, 0f0, 1f0))
                s <= 0f0 && break
                t += 1f0 + t * 0.03f0
            end
            shadow[i+1, j+1] = s
        end
    end
    ao = ones(Float32, N, N)
    for o in objs
        o.kind == TREE || continue
        len = o.h / tan_el * 0.85f0
        wid = o.h * 0.3f0
        # Search only from the tree to the tip of its shadow, plus a margin.
        margin = ceil(Int, wid) + 7
        xtip, ztip = floor(Int, -len * mx), floor(Int, -len * mz)
        cx, cz = floor(Int, o.x), floor(Int, o.z)
        for dz in ztip-margin:margin, dx in xtip-margin:margin
            px = Float32(cx + dx) - o.x; pz = Float32(cz + dz) - o.z
            along = -(px * mx + pz * mz)
            perp = abs(px * mz - pz * mx)
            i = mod(cx + dx, N) + 1; j = mod(cz + dz, N) + 1
            if 0f0 < along < len
                hw = wid * (1f0 - along / len)^0.7f0 + 0.2f0
                cov = clamp((hw - perp) * 1.2f0, 0f0, 1f0) * (1f0 - 0.3f0 * along / len)
                shadow[i, j] = min(shadow[i, j], 1f0 - 0.75f0 * cov)
            end
            r2 = px * px + pz * pz
            r2 < 36 && (ao[i, j] = min(ao[i, j], 1f0 - 0.35f0 * exp(-r2 / (wid * wid))))
        end
    end

    terrain = Matrix{NTuple{6,Float32}}(undef, N, N)
    @threads for j in 1:N
        for i in 1:N
            gx = (hm[mod1(i + 1, N), j] - hm[mod1(i - 1, N), j]) * 0.5f0
            gz = (hm[i, mod1(j + 1, N)] - hm[i, mod1(j - 1, N)]) * 0.5f0
            inv = 1f0 / sqrt(gx * gx + 1f0 + gz * gz)
            nx, ny, nz = -gx * inv, inv, -gz * inv
            diff = max(0f0, nx * MOON[1] + ny * MOON[2] + nz * MOON[3]) * shadow[i, j]
            amb = 0.55f0 + 0.45f0 * ny
            a = ao[i, j]
            terrain[i, j] = (hm[i, j],
                             a * (0.20f0 * amb + 1.05f0 * diff),
                             a * (0.25f0 * amb + 1.08f0 * diff),
                             a * (0.42f0 * amb + 1.15f0 * diff), nx, nz)
        end
    end

    stars = NTuple{4,Float32}[]
    while length(stars) < 4000
        v = randn(rng, 3); v ./= sqrt(sum(abs2, v))
        v[2] > 0.02 && push!(stars, (Float32(v[1]), Float32(v[2]), Float32(v[3]), Float32(rand(rng)^3)))
    end

    return World(terrain, objs, buckets, lights, stars, Int32.(findall(o -> o.kind == LANTERN, objs)))
end

# Half the width of a tree that lights can hang in, at height ly.
tree_halfwidth(ly) = 0.30f0 * (1f0 - (ly - 0.1f0) / 0.9f0) + 0.02f0

# A strand of lights in each Julia color, winding five times around the tree, with a twinkle that chases down it.
function giant_lights()
    lts = Light[]
    for (strand, color) in enumerate(JULIA_COLORS), i in 0:149
        u = i / 150f0
        ly = 0.95f0 - 0.82f0 * u
        θ = TAU * (5f0 * u + strand / 4f0)
        cos(θ) > -0.1f0 || continue
        push!(lts, (0.9f0 * tree_halfwidth(ly) * sin(θ), ly, color, -0.35f0 * i))
    end
    return lts
end

# ---- Renderer state ----

mutable struct Camera
    x::Float32; y::Float32; z::Float32
    fx::Float32; fz::Float32      # forward (horizontal, unit)
    rx::Float32; rz::Float32      # right
    pitch::Float32
    horizon::Float32
    f::Float32
end

struct Flakes
    x::Vector{Float32}; y::Vector{Float32}; z::Vector{Float32}
    size::Vector{Float32}; phase::Vector{Float32}
end

struct Visible
    zc::Float32; sx::Float32; sy::Float32; s::Float32
    idx::Int32
end

mutable struct Renderer
    W::Int; H::Int
    world::World
    cam::Camera
    flakes::Flakes
    img::Matrix{RGBf}
    zb::Matrix{Float32}
    obj::Matrix{Bool}      # pixel shows a tree, deer or lantern rather than terrain or sky
    # Objects are drawn front to back into these layers, then laid over the terrain and sky.
    front::Matrix{RGBf}    # color so far, already weighted by coverage
    cover::Matrix{Float32} # coverage so far
    objz::Matrix{Float32}  # depth of the nearest mostly-covering object
    ytop::Vector{Int}
    aurora::Matrix{NTuple{4,Float32}}   # per column: where the line of sight crosses the aurora
    naurora::Vector{Int}
    auralayer::Matrix{RGBf}             # the aurora's light, softened before it is added to the sky
    auralayer2::Matrix{RGBf}
    bloom::Matrix{RGBf}
    bloom2::Matrix{RGBf}
    vis::Vector{Visible}
    first::Bool
end

function Renderer(W, H; fov=70, seed=2025)
    world = build_world(seed)
    f = Float32(W / 2 / tan(deg2rad(fov) / 2))
    cam = Camera(0, 0, 0, 0, 1, 1, 0, 0, H / 2, f)
    rng = MersenneTwister(seed + 1)
    n = 32000
    flakes = Flakes(Float32.((2rand(rng, n) .- 1) .* FLAKE_R), Float32.(-6 .+ 20rand(rng, n)),
                    Float32.((2rand(rng, n) .- 1) .* FLAKE_R), Float32.(0.014 .+ 0.03rand(rng, n) .^ 2),
                    Float32.(2π .* rand(rng, n)))
    bw, bh = cld(W, 4), cld(H, 4)
    return Renderer(W, H, world, cam, flakes, zeros(RGBf, H, W), zeros(Float32, H, W), zeros(Bool, H, W),
                    zeros(RGBf, H, W), zeros(Float32, H, W), zeros(Float32, H, W), zeros(Int, W),
                    fill((0f0, 0f0, 0f0, 0f0), MAX_CROSS, W), zeros(Int, W), zeros(RGBf, H, W), zeros(RGBf, H, W),
                    zeros(RGBf, bh, bw), zeros(RGBf, bh, bw), Visible[], true)
end

@inline ground_height(w::World, x, z) = sample_wrapped(w.terrain, x, z)[1]

# Haze is brighter toward the moon.
@inline function fog_color(dx::Float32, dz::Float32)
    inv = 1f0 / sqrt(dx * dx + dz * dz)
    m = max(0f0, (dx * sin(MOON_AZ) + dz * cos(MOON_AZ)) * inv)
    g = m^6 * 0.10f0
    return RGBf(0.15f0 + g, 0.19f0 + g, 0.31f0 + g * 0.8f0)
end
@inline fogamount(z::Float32) = 1f0 - exp(-z * FOG)
@inline blend(c::RGBf, n::RGBf, a::Float32) = c + (n - c) * a

# Forward depth and rightward offset, from the camera, of a horizontal offset in world axes.
@inline view_coords(cam::Camera, dx::Float32, dz::Float32) = (dx * cam.fx + dz * cam.fz, dx * cam.rx + dz * cam.rz)
# Horizontal direction, with forward depth 1, through screen position sx (in pixels).
@inline function screen_ray(r::Renderer, sx::Float32)
    cam = r.cam
    u = (sx - r.W / 2f0) / cam.f
    return u, cam.fx + u * cam.rx, cam.fz + u * cam.rz
end
@inline column_ray(r::Renderer, col::Int) = screen_ray(r, col - 0.5f0)
# Screen position, and pixels per world unit, of a point at depth zc, offset xc right and y up.
@inline function project(r::Renderer, zc::Float32, xc::Float32, y::Float32)
    s = r.cam.f / zc
    return r.W / 2f0 + xc * s, r.cam.horizon - y * s, s
end

function update_camera!(r::Renderer, s::Float64, t::Float32, dt::Float32)
    cam = r.cam; w = r.world
    z = Float32(mod(s, WORLD))
    x = path_x(z)
    look = 16f0
    dx = path_x(z + look) - x
    sway = 0.04f0 * sin(0.23f0 * t) + 0.02f0 * sin(0.61f0 * t)
    a = atan(dx, look) + sway
    cam.fx, cam.fz = sin(a), cos(a)
    cam.rx, cam.rz = cam.fz, -cam.fx
    g0 = ground_height(w, x, z)
    g1 = ground_height(w, x + 4cam.fx, z + 4cam.fz)
    g2 = ground_height(w, x + 30cam.fx, z + 30cam.fz)
    cam.x, cam.z = x, z
    cam.y = 0.6f0 * g0 + 0.4f0 * g1 + 1.9f0 + 0.05f0 * sin(t * 2.3f0)
    target = 0.45f0 * (g2 - g0) / 30f0 - 0.035f0
    cam.pitch = r.first ? target : cam.pitch + (target - cam.pitch) * (1f0 - exp(-3f0 * dt))
    cam.horizon = r.H * 0.5f0 + cam.f * cam.pitch
    return nothing
end

# ---- Terrain, mountains and sky ----

@inline function ridge(a::Float32, seed::Float32)
    s = 0f0; amp = 1f0; k = 2f0
    for _ in 1:6
        s += amp * (1f0 - abs(sin(k * a * 0.5f0 + seed * k)))^2
        amp *= 0.5f0; k = k * 2.03f0 + 1f0
    end
    return s
end
@inline mountain_elev(a::Float32, layer::Int) =
    layer == 1 ? 0.012f0 + 0.040f0 * ridge(a, 1.7f0) : 0.03f0 + 0.075f0 * ridge(a + 0.8f0, 4.1f0)

function draw_terrain!(r::Renderer, t::Float32)
    (; W, H, cam, img, zb) = r
    tm = r.world.terrain
    hz, f = cam.horizon, cam.f
    L = headlight(cam)
    @threads for col in 1:W
        u, dx, dz = column_ray(r, col)
        fc = fog_color(dx, dz)
        ytop = H + 1
        z = 0.3f0
        @inbounds while z < ZMAX && ytop > 1
            wx = cam.x + z * dx; wz = cam.z + z * dz
            h, red, green, blue, nx, nz = sample_wrapped(tm, wx, wz)
            sy = hz - (h - cam.y) * f / z
            iy = max(1, floor(Int, sy) + 1)
            if iy < ytop
                c = RGBf(red, green, blue)
                alb = 0.85f0
                if z < 60f0
                    # Ski tracks along the trail, and glints in the snow
                    d = abs(wrapd(wx - path_x(wz)))
                    groove = exp(-((d - 0.45f0) / 0.07f0)^2) * smoothstep(60f0, 20f0, z)
                    k = 1f0 - 0.35f0 * groove
                    c = mapc(*, c, RGBf(k, k, 1f0 - 0.2f0 * groove))
                    alb *= k
                    gx = unsafe_trunc(Int, floor(wx * 40f0)); gz = unsafe_trunc(Int, floor(wz * 40f0))
                    hv = rand01(gx, gz, 7)
                    if hv > 0.9985f0 && z > 8f0 && ytop - iy < 3
                        sp = max(0f0, sin(t * 3f0 + hv * 5000f0)) * (1f0 - z / 60f0) * 1.5f0
                        c += RGBf(sp, sp, sp)
                    end
                end
                if z < 150f0
                    # Headlight: added to the moonlight, by how squarely the snow faces the lamp
                    ry = h - cam.y
                    b = beam(z * dx, ry, z * dz, L)
                    if b > 0f0
                        lx = L.x - z * dx; ly = L.y - ry; lz = L.z - z * dz
                        ny = sqrt(max(0f0, 1f0 - nx * nx - nz * nz))
                        ndl = (nx * lx + ny * ly + nz * lz) / sqrt(lx * lx + ly * ly + lz * lz)
                        c += HL_COLOR * (1.8f0 * b * max(0f0, (ndl + 0.3f0) / 1.3f0) * alb)
                    end
                end
                img[iy:ytop-1, col] .= blend(c, fc, fogamount(z))
                zb[iy:ytop-1, col] .= z
                ytop = iy
            end
            z += 0.011f0 * z + 0.015f0
        end
        # Two distant mountain ranges, nearest first
        a = atan(dx, dz)
        hlen = sqrt(1f0 + u * u)
        for layer in 1:2
            ytop > 1 || break
            e = mountain_elev(a, layer)
            sy = hz - tan(e) * hlen * f
            iy = max(1, floor(Int, sy) + 1)
            iy < ytop || continue
            slope = (mountain_elev(a + 0.002f0, layer) - e) / 0.002f0
            lit = clamp(0.55f0 - 2.2f0 * slope * (layer == 1 ? 1f0 : 0.7f0), 0.15f0, 1f0)
            haze = layer == 1 ? 0.55f0 : 0.72f0
            @inbounds for y in iy:ytop-1
                el = (hz - (y - 0.5f0)) / f / hlen
                v = clamp((e - el) / max(e, 1f-3), 0f0, 1f0)       # 0 at peak, 1 at base
                streak = vnoise(a * 260f0, el * 90f0, 31 + layer)
                snow = lit * (0.85f0 + 0.3f0 * streak) * (1f0 - 0.35f0 * v)
                c = RGBf(0.55f0, 0.60f0, 0.78f0) * snow + RGBf(0.08f0, 0.10f0, 0.16f0)
                img[y, col] = blend(c, fc, min(1f0, haze + 0.35f0 * v))
                zb[y, col] = 1f6
            end
            ytop = iy
        end
        r.ytop[col] = ytop
        zb[1:ytop-1, col] .= Inf32
    end
end

# The aurora is a few long, thin sheets hanging high above the land. Lengths are relative to the
# height of their lower edges.
struct Ribbon
    dir::Float32     # compass direction the sheet runs along
    offset::Float32  # how far it passes from overhead
    amp::Float32     # size of its sideways folds
    k::Float32       # how tightly it folds
    len::Float32     # half its length
    gain::Float32
    seed::Int
end
const RIBBONS = (Ribbon(0.8f0, -8f0, 2.5f0, 0.3f0, 30f0, 1f0, 41),
                 Ribbon(2.3f0, -5f0, 1.6f0, 0.7f0, 9f0, 0.9f0, 53))
const MAX_CROSS = 6

# Sideways position of the sheet's centre line at distance u along it.
@inline ribbon_w(R::Ribbon, u::Float32, t::Float32) = R.offset + R.amp * sin(R.k * u + 0.05f0 * t + R.seed) +
    0.8f0 * R.amp * (2f0 * vnoise(0.6f0 * R.k * u - 0.04f0 * t, 0.3f0, R.seed) - 1f0)

# Stores where a column's line of sight crosses each sheet: (distance, brightness, lower edge, height).
function find_aurora!(r::Renderer, col::Int, dx::Float32, dz::Float32, t::Float32)
    hl = sqrt(dx * dx + dz * dz); rx = dx / hl; rz = dz / hl
    n = 0
    @inbounds for R in RIBBONS
        ex, ez = sin(R.dir), cos(R.dir)       # along the sheet
        nx, nz = ez, -ex                      # across it
        ru = rx * ex + rz * ez; rw = rx * nx + rz * nz
        sd = 0.05f0
        fprev = sd * rw - ribbon_w(R, sd * ru, t)
        while sd < 60f0 && n < MAX_CROSS
            s2 = sd + 0.005f0 + 0.007f0 * sd
            u2 = s2 * ru
            f2 = s2 * rw - ribbon_w(R, u2, t)
            if (fprev < 0f0) != (f2 < 0f0)
                sx = sd + (s2 - sd) * fprev / (fprev - f2)
                u = sx * ru
                env = smoothstep(R.len, 0.6f0 * R.len, abs(u))
                if env > 0f0
                    # Seen edge-on the sheet looks brightest; it fades where it curls out of view, so no hard edge.
                    slope = (ribbon_w(R, u + 0.01f0, t) - ribbon_w(R, u - 0.01f0, t)) / 0.02f0
                    sina = abs(ru * slope - rw) / sqrt(1f0 + slope * slope)
                    edge = min(1f0 / max(sina, 0.3f0), 3f0) * smoothstep(0f0, 0.5f0, sina)
                    rays = 0.55f0 + 0.3f0 * vnoise(u * 18f0 + 0.3f0 * t, 0.4f0 * t, R.seed + 3) + 0.25f0 * vnoise(u * 60f0, 0.6f0 * t, R.seed + 7)
                    patches = 0.25f0 + 0.75f0 * smoothstep(0.2f0, 0.6f0, vnoise(u * 0.5f0 + 0.03f0 * t, 0.7f0, R.seed + 6))
                    bright = R.gain * env * edge * rays * patches * exp(-0.02f0 * sx) * smoothstep(60f0, 35f0, sx)
                    base = 1f0 + 0.15f0 * (2f0 * vnoise(u * 0.6f0, 0.02f0 * t, R.seed + 4) - 1f0)
                    tall = 0.35f0 + 0.65f0 * vnoise(u * 0.9f0 + 0.03f0 * t, 1.1f0, R.seed + 5)
                    n += 1
                    r.aurora[n, col] = (sx, bright, base, tall)
                end
            end
            sd = s2; fprev = f2
        end
    end
    r.naurora[col] = n
end

# The aurora seen at height-to-distance ratio `tanel`: a bright green lower edge, with purple above.
@inline function aurora_glow(r::Renderer, col::Int, tanel::Float32)
    c = RGBf(0, 0, 0)
    @inbounds for i in 1:r.naurora[col]
        sx, bright, base, tall = r.aurora[i, col]
        dh = sx * tanel - base
        dh > -0.15f0 || continue
        lit = smoothstep(-0.15f0, 0.08f0, dh)
        green = 0.17f0 * bright * lit * (exp(-max(dh, 0f0) / (0.5f0 * tall)) + 0.3f0 * exp(-max(dh, 0f0) / 0.1f0))
        purple = 0.08f0 * bright * smoothstep(0f0, 0.7f0, dh / tall) * exp(-dh / (1.6f0 * tall))
        c += RGBf(0.12f0, 1f0, 0.45f0) * green + RGBf(0.55f0, 0.12f0, 0.65f0) * purple
    end
    return c
end

function draw_sky!(r::Renderer, t::Float32)
    (; W, H, cam, img) = r
    hz, f = cam.horizon, cam.f
    rm = 0.042f0
    cosrm = cos(rm)
    @threads for col in 1:W
        _, dx, dz = column_ray(r, col)
        hl = sqrt(dx * dx + dz * dz)
        fc = fog_color(dx, dz)
        find_aurora!(r, col, dx, dz, t)
        r.auralayer[r.ytop[col]:H, col] .= RGBf(0, 0, 0)
        @inbounds for y in 1:r.ytop[col]-1
            v = (hz - (y - 0.5f0)) / f
            r.auralayer[y, col] = v > 0f0 ? aurora_glow(r, col, v / hl) : RGBf(0, 0, 0)
            inv = 1f0 / sqrt(hl * hl + v * v)
            el = asin(clamp(v * inv, -1f0, 1f0))
            g = clamp(el / 0.7f0, 0f0, 1f0)^0.55f0
            c = blend(fc, RGBf(0.008f0, 0.014f0, 0.055f0), g)
            # Moon disc and glow
            px, py, pz = dx * inv, v * inv, dz * inv
            cm = px * MOON[1] + py * MOON[2] + pz * MOON[3]
            if cm > 0.5f0
                glow = 0.35f0 * exp((cm - 1f0) * 900f0) + 0.12f0 * exp((cm - 1f0) * 60f0) + 0.05f0 * exp((cm - 1f0) * 8f0)
                c += RGBf(0.9f0, 0.92f0, 1f0) * glow
                if cm > cosrm - 0.002f0
                    mx = (px * MOON_E1[1] + pz * MOON_E1[3]) / rm
                    my = (px * MOON_E2[1] + py * MOON_E2[2] + pz * MOON_E2[3]) / rm
                    rr = mx * mx + my * my
                    edge = clamp((1f0 - sqrt(rr)) * rm * f * 0.7f0, 0f0, 1f0)
                    maria = vnoise(mx * 2.5f0 + 3f0, my * 2.5f0 + 1f0, 5) * 0.6f0 + vnoise(mx * 7f0, my * 7f0, 6) * 0.4f0
                    b = (1.25f0 - 0.35f0 * smoothstep(0.45f0, 0.7f0, maria)) * (1f0 - 0.15f0 * rr) + 0.1f0 * (mx + my)
                    c = blend(c, RGBf(0.98f0, 0.96f0, 0.88f0) * b, edge)
                end
            end
            img[y, col] = c
        end
    end
    # Blur the aurora sideways, so it looks diffuse and folds don't start with a hard edge.
    box_blur!(r.auralayer2, r.auralayer, 6, 2)
    box_blur!(r.auralayer, r.auralayer2, 6, 2)
    @threads for col in 1:W
        @inbounds for y in 1:r.ytop[col]-1
            img[y, col] += r.auralayer[y, col]
        end
    end
    # Stars
    for (sxd, syd, szd, br) in r.world.stars
        zc, xc = view_coords(cam, sxd, szd)
        zc > 0.05f0 || continue
        sx, sy, _ = project(r, zc, xc, syd)
        ix = floor(Int, sx) + 1; iy = floor(Int, sy) + 1
        (1 <= ix <= W && 1 <= iy <= H) || continue
        @inbounds isinf(r.zb[iy, ix]) || continue
        tw = 0.55f0 + 0.45f0 * sin(t * (2f0 + 3f0 * br) + br * 300f0)
        cm = sxd * MOON[1] + syd * MOON[2] + szd * MOON[3]
        b = (0.25f0 + 1.1f0 * br) * tw * smoothstep(0.02f0, 0.15f0, syd) * smoothstep(0.995f0, 0.97f0, cm)
        @inbounds img[iy, ix] += RGBf(0.95f0, 0.97f0, 1f0) * b
        if br > 0.6f0
            for (ox, oy) in ((1, 0), (-1, 0), (0, 1), (0, -1))
                jx, jy = ix + ox, iy + oy
                (1 <= jx <= W && 1 <= jy <= H) && isinf(r.zb[jy, jx]) &&
                    (@inbounds img[jy, jx] += RGBf(0.9f0, 0.95f0, 1f0) * (b * 0.3f0))
            end
        end
    end
end

# ---- Objects: pines, deer, lanterns ----

# Pine tiers for 5, 6 and 7 tiers: (base, top, base half-width) in tree heights, top tier first.
const TREE_Y0 = 0.10f0
const TREE_TIERS = [map(tiers-1:-1:0) do k
    kb = TREE_Y0 + (1f0 - TREE_Y0) * k / tiers * 0.93f0
    kt = k == tiers - 1 ? 1f0 : kb + (1f0 - TREE_Y0) * 1.8f0 / tiers
    (kb, kt, 0.33f0 * (1f0 - (kb - TREE_Y0) / (1f0 - TREE_Y0))^0.9f0 + 0.035f0)
end for tiers in 5:7]

# Widest the tree can be in each of 256 height bands, so empty pixels are skipped cheaply.
const TREE_ENV = [begin
    lo = (b - 1) / 256f0; hi = b / 256f0
    e = (-0.04f0 < hi && lo < 0.16f0) ? 0.03f0 : 0f0
    for (kb, kt, R) in TREE_TIERS[ti]
        (kb - 0.045f0 < hi && lo < kt) || continue
        e = max(e, R * 1.12f0 * (1f0 - clamp((lo - kb) / (kt - kb), 0f0, 1f0)))
    end
    e
end for b in 1:256, ti in 1:3]

# Pine at lx across and ly up, in tree heights; pxs is one pixel. Returns coverage and color weighted by it.
@inline function tree_sample(lx::Float32, ly::Float32, pxs::Float32, seed::Int, side::Float32, detail::Float32)
    ti = 1 + seed % 3
    tiers = 4 + ti
    ax = abs(lx)
    cov = 0f0; acc = RGBf(0, 0, 0)
    bin = clamp(unsafe_trunc(Int, floor(ly * 256f0)) + 1, 1, 256)
    @inbounds ax > TREE_ENV[bin, ti] + pxs && return (cov, acc)
    if ly > TREE_Y0 - 0.06f0
        for (i, (kb, kt, R)) in enumerate(TREE_TIERS[ti])
            k = tiers - i
            (ly < kb - 0.045f0 - pxs || ly > kt) && continue
            bot = kb - 0.04f0 * (ax / R)^2 + 0.012f0
            ly < bot - pxs && continue
            tt = clamp((ly - kb) / (kt - kb), 0f0, 1f0)
            row = unsafe_trunc(Int, floor(ly * 260f0))
            jag = 1f0 + (0.22f0 * rand01(k, row, seed) - 0.11f0) * detail
            hw = R * (1f0 - tt) * (1f0 - 0.1f0 * tt) * jag
            c = clamp((hw - ax) / pxs + 0.5f0, 0f0, 1f0) * clamp((ly - bot) / pxs + 0.5f0, 0f0, 1f0)
            c <= 0f0 && continue
            light = 0.45f0 + 0.45f0 * side * lx / R + 0.35f0 * (1f0 - tt) - 0.25f0 * smoothstep(0f0, 0.05f0, kt - ly) * (k < tiers - 1)
            needle = 1f0 + (rand01(unsafe_trunc(Int, floor(lx * 320f0)), row, seed + k) - 0.5f0) * 0.7f0 * detail
            sn = vnoise(lx * 45f0 + k * 7f0, ly * 70f0, seed)
            depth = (hw - ax) / R
            snow = smoothstep(0.55f0, 0.7f0, sn + 0.45f0 * (1f0 - depth * 6f0) - 0.25f0 * tt) +
                   smoothstep(0.78f0, 0.86f0, vnoise(lx * 90f0, ly * 90f0 + k * 13f0, seed + 3)) * (1f0 - tt)
            snow = clamp(snow, 0f0, 1f0) * (0.85f0 + 0.15f0 * detail)
            l = max(0.1f0, light)
            p = blend(RGBf(0.035f0, 0.11f0, 0.075f0) * (l * needle), RGBf(0.78f0, 0.84f0, 0.98f0) * (0.45f0 + 0.5f0 * l), snow)
            wgt = (1f0 - cov) * c
            acc += p * wgt
            cov += wgt
            cov > 0.995f0 && return (cov, acc)
        end
    end
    if -0.03f0 < ly < 0.16f0
        c = clamp((0.028f0 - ax) / pxs + 0.5f0, 0f0, 1f0)
        if c > 0f0
            wgt = (1f0 - cov) * c
            acc += RGBf(1.3f0, 1f0, 0.8f0) * ((0.09f0 + 0.05f0 * side * sign(lx)) * wgt)   # trunk
            cov += wgt
        end
    end
    return (cov, acc)
end

@inline function sd_taper(px, py, ax, ay, bx, by, ra, rb)
    pax = px - ax; pay = py - ay; bax = bx - ax; bay = by - ay
    h = clamp((pax * bax + pay * bay) / (bax * bax + bay * bay), 0f0, 1f0)
    return sqrt((pax - bax * h)^2 + (pay - bay * h)^2) - (ra + (rb - ra) * h)
end
@inline sd_capsule(px, py, ax, ay, bx, by, r) = sd_taper(px, py, ax, ay, bx, by, r, r)
@inline sd_ellipse(px, py, cx, cy, a, b) = (sqrt(((px - cx) / a)^2 + ((py - cy) / b)^2) - 1f0) * min(a, b)
@inline smin(a, b, k) = (h = clamp(0.5f0 + 0.5f0 * (b - a) / k, 0f0, 1f0); b + (a - b) * h - k * h * (1f0 - h))
@inline nearest(a, b) = b[1] < a[1] ? b : a   # of two (distance, anything) pairs

# Deer in profile, in meters, facing +x. Returns signed distance and a shade id.
@inline function deer_sdf(px::Float32, py::Float32, graze::Float32)
    d = sd_ellipse(px, py, 0f0, 1.0f0, 0.52f0, 0.21f0)
    d = smin(d, sd_ellipse(px, py, 0.34f0, 1.0f0, 0.24f0, 0.24f0), 0.08f0)
    d = smin(d, sd_ellipse(px, py, -0.36f0, 1.03f0, 0.23f0, 0.24f0), 0.08f0)
    nx = 0.66f0 + 0.2f0 * graze; ny = 1.5f0 - 0.95f0 * graze
    d = smin(d, sd_taper(px, py, 0.4f0, 1.08f0, nx, ny, 0.13f0, 0.065f0), 0.06f0)
    di = nearest((d, 1), (min(sd_taper(px, py, nx, ny, nx + 0.25f0, ny - 0.07f0 - 0.1f0 * graze, 0.085f0, 0.035f0),
                              sd_ellipse(px, py, nx - 0.05f0, ny + 0.12f0, 0.035f0, 0.08f0)), 2))   # head and ear
    for hx in (0.38f0, 0.27f0)   # front legs
        di = nearest(di, (sd_taper(px, py, hx, 0.95f0, hx + 0.02f0, 0.02f0, 0.055f0, 0.022f0), 3))
    end
    for hx in (-0.34f0, -0.45f0) # hind legs, bent at the hock
        di = nearest(di, (min(sd_taper(px, py, hx, 0.95f0, hx - 0.07f0, 0.45f0, 0.075f0, 0.03f0),
                              sd_taper(px, py, hx - 0.07f0, 0.45f0, hx - 0.03f0, 0.02f0, 0.03f0, 0.022f0)), 3))
    end
    return nearest(di, (sd_ellipse(px, py, -0.56f0, 1.1f0, 0.06f0, 0.1f0), 4))   # tail
end

# Draws one object's pixels within the columns xs. `shade(px, py)` gets the pixel's offset from
# the object's base in pixels (x right, y up) and returns its coverage and color.
@inline function splat!(shade::F, r::Renderer, v::Visible, xs, halfwidth::Float32, up::Float32, down::Float32,
                        mincov::Float32) where {F}
    (; front, cover, zb) = r
    _, fdx, fdz = screen_ray(r, v.sx)
    fc = fog_color(fdx, fdz); fa = fogamount(v.zc)
    cols = intersect(xs, floor(Int, v.sx - halfwidth)+1:ceil(Int, v.sx + halfwidth))
    rows = intersect(1:r.H, floor(Int, v.sy - up)+1:ceil(Int, v.sy + down))
    @inbounds for col in cols, row in rows
        a = cover[row, col]
        # Skip pixels hidden by the ground or by nearer objects, before the costly shading.
        (v.zc < zb[row, col] && a < 0.995f0) || continue
        cov, c = shade(col - 0.5f0 - v.sx, v.sy - (row - 0.5f0))
        cov > mincov || continue
        w = (1f0 - a) * cov
        front[row, col] += blend(c, fc, fa) * w
        cover[row, col] = a + w
        if cov > 0.5f0 && !r.obj[row, col]
            r.objz[row, col] = v.zc; r.obj[row, col] = true
        end
    end
end

# Depth of the nearest thing in a pixel, once objects are drawn. The depth buffer holds only terrain and sky.
@inline depth(r::Renderer, row, col) = r.obj[row, col] ? r.objz[row, col] : r.zb[row, col]

# Lays the object layer over the terrain and sky in the columns xs, and clears it.
function composite_objects!(r::Renderer, xs)
    (; img, front, cover) = r
    @inbounds for col in xs, row in 1:r.H
        a = cover[row, col]
        img[row, col] = front[row, col] + img[row, col] * (1f0 - a)
        front[row, col] = RGBf(0, 0, 0); cover[row, col] = 0f0
    end
end

# The dots of the Julia logo: offsets across and up, in dot radii. The first three Julia colors are theirs.
const JULIA_DOTS = ((0f0, 2.31f0), (-1.33f0, 0f0), (1.33f0, 0f0))

# A glowing Julia logo on top of a tree hp pixels tall.
function draw_julia_logo!(r::Renderer, v::Visible, xs, hp::Float32, t::Float32)
    rad = 0.034f0 * hp
    glow = (1.7f0 + 0.3f0 * sin(t * 2f0)) * (1f0 - fogamount(v.zc))
    for ((dx, dy), c) in zip(JULIA_DOTS, JULIA_COLORS)
        x = dx * rad; y = 1.03f0 * hp + dy * rad
        glow_dot!(r, v.sx + x, v.sy - y, 3.5f0 * rad, c, glow, v.zc, xs)
        splat!(r, v, xs, 2.4f0 * rad, y + 1.1f0 * rad, 1.1f0 * rad - y, 0f0) do px, py
            clamp(rad - hypot(px - x, py - y) + 0.5f0, 0f0, 1f0), c * 1.4f0
        end
    end
end

const LANTERN_Y = 2.37f0   # height of the lantern's light above the ground

function draw_object!(r::Renderer, v::Visible, xs, t::Float32)
    o = r.world.objs[v.idx]
    (; s, zc) = v
    fa = fogamount(zc)
    # How far the moon is to the right of this object, as seen from the camera (-1 to 1)
    _, dx, dz = screen_ray(r, v.sx)
    side = (sin(MOON_AZ) * dz - cos(MOON_AZ) * dx) / sqrt(dx * dx + dz * dz)
    # Glows go in before the object itself: drawing front to back puts them on top of it.
    if o.kind == TREE
        hp = o.h * s
        if o.flag
            rad = max(0.7f0, 0.011f0 * hp)
            for (lx, ly, color, ph) in r.world.lights[v.idx]
                tw = 0.35f0 + 0.65f0 * max(0f0, sin(t * 2.5f0 + ph))
                glow_dot!(r, v.sx + lx * hp, v.sy - ly * hp, rad, color, 2.2f0 * tw * (1f0 - fa), zc, xs)
            end
            if v.idx == lastindex(r.world.objs)   # the giant tree
                draw_julia_logo!(r, v, xs, hp, t)
            else
                glow_dot!(r, v.sx, v.sy - 1.01f0 * hp, max(1.2f0, 0.025f0 * hp), RGBf(1f0, 0.85f0, 0.4f0),
                          3f0 * (0.8f0 + 0.2f0 * sin(t * 3f0)) * (1f0 - fa), zc, xs)
            end
        end
        pxs = 1f0 / hp
        detail = clamp(hp / 160f0, 0.15f0, 1f0)
        splat!(r, v, xs, 0.4f0 * hp, hp, 0.03f0 * hp, 0.003f0) do px, py
            cov, c = tree_sample(px * pxs, py * pxs, pxs, o.seed, side, detail)
            cov, c / cov
        end
    elseif o.kind == DEER
        facing = o.flag ? 1f0 : -1f0
        graze = smoothstep(0.3f0, 0.7f0, 0.5f0 + 0.5f0 * sin(t * 0.35f0 + o.seed))
        ps = o.h * s   # pixels per deer-scaled meter
        splat!(r, v, xs, 1.3f0 * s, 2f0 * ps, 0.05f0 * s, 0f0) do px, py
            px *= facing / ps; py /= ps
            d, id = deer_sdf(px, py, graze)
            rim = smoothstep(0.85f0, 1.2f0, py) * 0.4f0 * (id == 1)
            lit = 0.6f0 + 0.4f0 * side * facing * px + rim
            base = id == 4 ? RGBf(0.55f0, 0.5f0, 0.48f0) : id == 3 ? RGBf(0.24f0, 0.17f0, 0.12f0) :
                   (py < 0.88f0 && id == 1) ? RGBf(0.42f0, 0.36f0, 0.31f0) : RGBf(0.30f0, 0.21f0, 0.14f0)
            clamp(0.5f0 - d * ps, 0f0, 1f0), base * lit
        end
    else
        flick = 0.9f0 + 0.1f0 * sin(t * 9f0 + o.seed) * sin(t * 5.3f0)
        dark = RGBf(0.07f0, 0.06f0, 0.05f0)
        glow_dot!(r, v.sx, v.sy - LANTERN_Y * s, max(2f0, 0.9f0 * s), RGBf(1f0, 0.62f0, 0.25f0), 0.55f0 * flick * (1f0 - fa), zc, xs)
        splat!(r, v, xs, 0.25f0 * s, 2.75f0 * s, 0f0, 0f0) do px, py
            px /= s; py /= s
            lamp = abs(px) < 0.1f0 && abs(py - LANTERN_Y) < 0.16f0 ? RGBf(2.4f0, 1.5f0, 0.6f0) * flick : dark
            cap = py > 2.6f0 ? RGBf(0.8f0, 0.85f0, 0.95f0) : dark
            dc = (sd_capsule(px, py, 0f0, 0f0, 0f0, 2.1f0, 0.045f0), dark)   # post
            dc = nearest(dc, (sd_capsule(px, py, 0f0, LANTERN_Y - 0.05f0, 0f0, LANTERN_Y + 0.05f0, 0.12f0), lamp))
            d, c = nearest(dc, (sd_capsule(px, py, -0.13f0, 2.58f0, 0.13f0, 2.58f0, 0.05f0), cap))
            clamp(0.5f0 - d * s, 0f0, 1f0), c
        end
    end
end

# Soft additive glow in the object layer at depth zc, hidden by nearer ground and clipped to the columns xs.
@inline function glow_dot!(r::Renderer, sx::Float32, sy::Float32, rad::Float32, c::RGBf, I::Float32, zc::Float32, xs)
    ri = ceil(Int, rad * 2f0)
    cx = floor(Int, sx) + 1; cy = floor(Int, sy) + 1
    inv = 1f0 / (rad * rad)
    @inbounds for col in intersect(xs, cx-ri:cx+ri), row in intersect(1:r.H, cy-ri:cy+ri)
        dx = col - 0.5f0 - sx; dy = row - 0.5f0 - sy
        q = (dx * dx + dy * dy) * inv
        (q < 4f0 && zc < r.zb[row, col]) || continue
        a = I * (exp(-q * 2.5f0) + 0.15f0 * (1f0 - q / 4f0))
        r.front[row, col] += c * (a * (1f0 - r.cover[row, col]))
    end
end

# Warm light from a lantern on the snow around it, which can be in view when the lantern isn't.
function light_pool!(r::Renderer, k::Int32, xs)
    cam = r.cam; o = r.world.objs[k]
    rad = 9f0
    lx = wrapd(o.x - cam.x); lz = wrapd(o.z - cam.z)
    zc, xc = view_coords(cam, lx, lz)
    (-rad < zc < 90f0 && abs(xc) - rad < (zc + rad) * (r.W / 2f0) / cam.f) || return
    ly = o.y + LANTERN_Y
    flick = 0.9f0 + 0.1f0 * sin(o.seed * 3f0)
    @inbounds for col in xs
        _, dx, dz = column_ray(r, col)
        for row in 1:r.H
            z = r.zb[row, col]
            z < 200f0 || continue
            px = z * dx - lx; pz = z * dz - lz
            py = cam.y + (cam.horizon - (row - 0.5f0)) * z / cam.f - ly
            d2 = px * px + py * py + pz * pz
            d2 < rad * rad || continue
            I = 1.6f0 * flick / (1f0 + d2 * 0.45f0) * smoothstep(rad * rad, rad * rad * 0.4f0, d2) * (1f0 - fogamount(z))
            r.img[row, col] += RGBf(1f0, 0.6f0, 0.28f0) * I
        end
    end
end

function collect_visible!(r::Renderer)
    (; cam, vis) = r
    w = r.world
    empty!(vis)
    edge = (r.W / 2f0) / cam.f   # the screen's edge is this far right per unit of depth
    function consider(k, zmax)
        o = w.objs[k]
        zc, xc = view_coords(cam, wrapd(o.x - cam.x), wrapd(o.z - cam.z))
        (0.6f0 < zc < zmax && abs(xc) - o.h * 0.5f0 < zc * edge) &&
            push!(vis, Visible(zc, project(r, zc, xc, o.y - cam.y)..., k))
    end
    for bj in 1:NB, bi in 1:NB
        bx = wrapd((bi - 0.5f0) * BUCKET - cam.x); bz = wrapd((bj - 0.5f0) * BUCKET - cam.z)
        zc, xc = view_coords(cam, bx, bz)
        m = BUCKET * 0.75f0
        (zc > -m && zc < ZOBJ + m && abs(xc) < (zc + m) * edge + m) || continue
        foreach(k -> consider(k, ZOBJ), w.buckets[bi, bj])
    end
    consider(lastindex(w.objs), ZMAX)   # the giant tree can be seen from as far as the terrain is drawn
    sort!(vis; by=v -> v.zc)   # nearest first
end

# The train's headlight, relative to the camera, in world axes.
const HL_COLOR = RGBf(1.0, 0.93, 0.8)
struct Headlight
    x::Float32; y::Float32; z::Float32       # position
    dx::Float32; dy::Float32; dz::Float32    # direction
    rx::Float32; rz::Float32                 # rightward, across the beam
end
@inline function headlight(cam::Camera)
    p = cam.pitch - 0.02f0
    return Headlight(0.8f0 * cam.fx, -1.3f0, 0.8f0 * cam.fz, cos(p) * cam.fx, sin(p), cos(p) * cam.fz, cam.rx, cam.rz)
end
# The beam is wider than it is tall.
@inline function beam(qx::Float32, qy::Float32, qz::Float32, L::Headlight)
    dx = qx - L.x; dy = qy - L.y; dz = qz - L.z
    along = dx * L.dx + dy * L.dy + dz * L.dz
    along > 0.2f0 || return 0f0
    lat = (dx * L.rx + dz * L.rz) / along
    ver = (dy - along * L.dy) / along
    e = lat * lat * 5f0 + ver * ver * 28f0
    e < 1f0 || return 0f0
    return smoothstep(1f0, 0.1f0, e) / (1f0 + 0.003f0 * (dx * dx + dy * dy + dz * dz))
end

# Lights whatever the beam falls on, plus a faint glow where it crosses the snowy air.
function draw_headlight!(r::Renderer, xs)
    (; cam, img) = r
    L = headlight(cam)
    @inbounds for col in xs
        _, dx, dz = column_ray(r, col)
        for row in 1:r.H
            v = (cam.horizon - (row - 0.5f0)) / cam.f
            z = depth(r, row, col)
            smax = min(z, 45f0)
            jit = ((col & 3) + 4 * (row & 3)) / 16f0
            acc = 0f0
            for k in 0:5
                s = smax * (k + jit) / 6f0
                acc += beam(s * dx, s * v, s * dz, L)
            end
            scat = acc / 6f0 * smax * sqrt(dx * dx + dz * dz + v * v) * 0.016f0
            c = img[row, col]
            if z < 150f0 && r.obj[row, col]
                k = 1.05f0 * beam(z * dx, z * v, z * dz, L) * (1f0 - fogamount(z))
                c += mapc(*, c, HL_COLOR) * k
            end
            img[row, col] = c + HL_COLOR * scat
        end
    end
end

function draw_flakes!(r::Renderer, xs)
    (; W, H, cam, img) = r
    fl = r.flakes
    L = headlight(cam)
    @inbounds for i in eachindex(fl.x)
        x, y, z = fl.x[i], fl.y[i], fl.z[i]
        zc, xc = view_coords(cam, x, z)
        zc > 0.3f0 || continue
        sx, sy, s = project(r, zc, xc, y)
        rad = min(fl.size[i] * s, 16f0)
        ri = ceil(Int, rad)
        cx = floor(Int, sx) + 1; cy = floor(Int, sy) + 1
        cols = intersect(xs, cx-ri:cx+ri); rows = intersect(1:H, cy-ri:cy+ri)
        (isempty(cols) || isempty(rows)) && continue
        if 1 <= cx <= W && 1 <= cy <= H
            zc < depth(r, cy, cx) || continue
        end
        fa = fogamount(zc * 2f0)
        # Near flakes are out of focus: bigger and fainter
        lit = beam(x, y, z, L)
        alpha = min(1f0, 0.85f0 * min(1f0, 1.6f0 / max(rad, 0.6f0))^1.2f0 * (1f0 - fa) * (1f0 + 1.5f0 * lit))
        fc = RGBf(0.85f0, 0.88f0, 0.97f0) + RGBf(3.5f0, 3.2f0, 2.6f0) * lit
        if rad < 0.9f0
            (cx in cols && cy in rows) || continue
            img[cy, cx] = blend(img[cy, cx], fc, alpha * min(1f0, rad * 1.6f0 + 0.25f0))
        else
            inv = 1f0 / (rad * rad)
            for col in cols, row in rows
                dx = col - 0.5f0 - sx; dy = row - 0.5f0 - sy
                q = (dx * dx + dy * dy) * inv
                q < 1f0 || continue
                a = alpha * (1f0 - q)^1.5f0
                img[row, col] = blend(img[row, col], fc, a)
            end
        end
    end
end

function update_flakes!(r::Renderer, mx::Float32, my::Float32, mz::Float32, dt::Float32, t::Float32)
    fl = r.flakes
    @inbounds for i in eachindex(fl.x)
        ph = fl.phase[i]
        x = fl.x[i] - mx + (0.9f0 + 0.6f0 * sin(t * 0.5f0 + ph)) * dt
        y = fl.y[i] - my - (0.8f0 + 30f0 * fl.size[i]) * dt
        z = fl.z[i] - mz + 0.4f0 * sin(t * 1.3f0 + 2f0 * ph) * dt
        fl.x[i] = wrapinto(x, -FLAKE_R, 2FLAKE_R)
        fl.z[i] = wrapinto(z, -FLAKE_R, 2FLAKE_R)
        fl.y[i] = wrapinto(y, -6f0, 20f0)
    end
end

# ---- Post-processing ----

# Adds bloom around bright lights, darkens the corners and softens the highlights.
function finish!(r::Renderer)
    (; W, H, img) = r
    b, b2 = r.bloom, r.bloom2
    bh, bw = size(b)
    @threads for bx in 1:bw
        @inbounds for by in 1:bh
            acc = RGBf(0, 0, 0)
            for x in 4bx-3:min(W, 4bx), y in 4by-3:min(H, 4by)
                c = img[y, x]
                l = 0.3f0 * c.r + 0.59f0 * c.g + 0.11f0 * c.b
                acc += c * (max(0f0, l - 1.0f0) / max(l, 1f-4))
            end
            b[by, bx] = acc / 16f0
        end
    end
    for _ in 1:3
        box_blur!(b2, b, 3, 2)
        box_blur!(b, b2, 3, 1)
    end
    @threads for x in 1:W
        fx = (x - 0.5f0) / 4f0 + 0.5f0
        x0 = clamp(floor(Int, fx), 1, bw); x1 = min(bw, x0 + 1); tx = clamp(fx - x0, 0f0, 1f0)
        vx = 0.8f0 * (2f0 * x / W - 1f0)^2
        @inbounds for y in 1:H
            fy = (y - 0.5f0) / 4f0 + 0.5f0
            y0 = clamp(floor(Int, fy), 1, bh); y1 = min(bh, y0 + 1); ty = clamp(fy - y0, 0f0, 1f0)
            c0 = blend(b[y0, x0], b[y0, x1], tx); c1 = blend(b[y1, x0], b[y1, x1], tx)
            c = img[y, x] + blend(c0, c1, ty) * 1.4f0
            d2 = vx + (2f0 * y / H - 1f0)^2
            img[y, x] = mapc(tonemap, c * (1f0 - 0.32f0 * d2 * (1f0 + 0.25f0 * d2)))
        end
    end
end

# Box blur along dimension `dim` (1 down, 2 across).
function box_blur!(dst, src, rad, dim)
    @threads for j in axes(src, 3 - dim)
        blur_line!(selectdim(dst, 3 - dim, j), selectdim(src, 3 - dim, j), rad)
    end
end
function blur_line!(d, s, rad)
    n = 1f0 / (2rad + 1); len = length(s)
    @inbounds for i in 1:len
        acc = RGBf(0, 0, 0)
        for k in -rad:rad
            acc += s[clamp(i + k, 1, len)]
        end
        d[i] = acc * n
    end
end

@inline tonemap(x::Float32) = x < 0.8f0 ? x : 0.8f0 + 0.2f0 * (1f0 - exp(-(x - 0.8f0) * 5f0))

# ---- Frame ----

function render_frame!(r::Renderer, dist::Float64, time::Float64, dt::Float64)
    t = Float32(time)
    cam = r.cam
    ox, oy, oz = cam.x, cam.y, cam.z
    update_camera!(r, dist, t, Float32(dt))
    if r.first
        r.first = false
    else
        update_flakes!(r, wrapd(cam.x - ox), cam.y - oy, wrapd(cam.z - oz), Float32(min(dt, 1.0)), t)
    end
    fill!(r.obj, false)
    draw_terrain!(r, t)
    draw_sky!(r, t)
    collect_visible!(r)
    # Flakes can check depth in another strip, so all objects are drawn before any flakes.
    strips = collect(Iterators.partition(1:r.W, cld(r.W, 2nthreads())))
    @threads :dynamic for xs in strips
        foreach(k -> light_pool!(r, k, xs), r.world.lanterns)
        foreach(v -> draw_object!(r, v, xs, t), r.vis)
    end
    @threads :dynamic for xs in strips
        composite_objects!(r, xs)
        draw_headlight!(r, xs)
        draw_flakes!(r, xs)
    end
    finish!(r)
    return nothing
end

# ---- Sixel palette ----

# Fits one palette to frames from along the track, so encoding each frame is fast and colors
# don't flicker. Black, white and the light colors are always in it.
function fit_palette(r::Renderer)
    samples = map(enumerate(range(0, 950, length=10))) do (k, d)
        render_frame!(r, d, d / 7 + 2k, 1 / 24)
        r.img[1:3:end, 1:3:end]
    end
    r.first = true
    fixed = [RGBf(0, 0, 0), RGBf(1, 1, 1), RGBf(1, 0.64, 0.3), LIGHT_COLORS..., JULIA_COLORS...]
    return Sixel.SixelPalette(samples; fixed)
end

# Run it!
snow()
