# The browser's Renderer draws a strip of the picture: W columns, of which `inner` are shown. The
# rest are a margin, so that the aurora's sideways blur matches the next strip.
mutable struct Renderer
    W::Int; H::Int
    full::Float32        # width of the whole picture
    mid::Float32         # column of the whole picture's middle, in this strip
    inner::UnitRange{Int}
    world::World
    cam::Camera
    flakes::Flakes
    img::LinMat{RGBf}
    zb::LinMat{Float32}
    obj::LinMat{Bool}
    front::LinMat{RGBf}
    cover::LinMat{Float32}
    objz::LinMat{Float32}
    ytop::Vector{Int}
    aurora::Matrix{NTuple{4,Float32}}
    naurora::Vector{Int}
    auralayer::LinMat{RGBf}
    auralayer2::LinMat{RGBf}
    out::Int32           # address of the finished strip
    vis::Vector{Visible}
    first::Bool
end

const MARGIN = 12

# ---- Loading the world, which web/build.jl made ----

# Reads through the file that JavaScript put in memory.
mutable struct Reader
    at::Int32
end
function f32!(rd::Reader)
    x = linear_mem_load_f32(rd.at); rd.at += Int32(4)
    return x
end
function i32!(rd::Reader)
    x = linear_mem_load_i32(rd.at); rd.at += Int32(4)
    return x
end

struct Scene
    world::World
    flakes::Flakes
    free::Int32          # address of the first free byte
end

# `at` is the address of the file, with room for the terrain before it, from address 64.
function load_scene(at::Int32)::Scene
    rd = Reader(at)
    nobj, nlight, nstar, nflake = i32!(rd), i32!(rd), i32!(rd), i32!(rd)
    lo, hi = f32!(rd), f32!(rd)
    objs = Vector{Obj}(undef, 0)
    lanterns = Int32[]
    lights = Vector{Vector{Light}}(undef, 0)
    for k in 1:nobj
        x, y, z, h = f32!(rd), f32!(rd), f32!(rd), f32!(rd)
        kind = i32!(rd); seed = i32!(rd); flag = i32!(rd)
        push!(objs, Obj(x, y, z, h, kind == 0 ? TREE : kind == 1 ? DEER : LANTERN, Int(seed), flag != 0))
        push!(lights, Light[])
        kind == 2 && push!(lanterns, k % Int32)
    end
    for _ in 1:nlight
        k = Int(i32!(rd))
        lx, ly, cr, cg, cb, ph = f32!(rd), f32!(rd), f32!(rd), f32!(rd), f32!(rd), f32!(rd)
        push!(lights[k], (lx, ly, RGBf(cr, cg, cb), ph))
    end
    stars = NTuple{4,Float32}[]
    for _ in 1:nstar
        x, y, z, b = f32!(rd), f32!(rd), f32!(rd), f32!(rd)
        push!(stars, (x, y, z, b))
    end
    n = Int(nflake)
    flakes = Flakes(floats(rd, n), floats(rd, n), floats(rd, n), floats(rd, n), floats(rd, n))

    buckets = Matrix{Vector{Int32}}(undef, NB, NB)
    for j in 1:NB, i in 1:NB
        buckets[i, j] = Int32[]
    end
    for k in 1:length(objs)-1   # the giant tree, which is last, stays out
        o = objs[k]
        bi = mod(unsafe_trunc(Int, floor(o.x)), WORLD) ÷ BUCKET + 1
        bj = mod(unsafe_trunc(Int, floor(o.z)), WORLD) ÷ BUCKET + 1
        push!(buckets[bi, bj], k % Int32)
    end
    return Scene(World(load_terrain(rd.at, lo, hi), objs, buckets, lights, stars, lanterns), flakes, rd.at)
end

function floats(rd::Reader, n::Int)
    v = Vector{Float32}(undef, n)
    for i in 1:n
        v[i] = f32!(rd)
    end
    return v
end

# Heights are 16 bits, as differences down each column, in a plane of low bytes and one of high
# bytes. Shadow and ambient occlusion follow, at 8 bits each.
function load_terrain(at::Int32, lo::Float32, hi::Float32)
    N = WORLD; n = Int32(N * N)
    tm = LinMat{NTuple{6,Float32}}(Int32(64), Int32(N), Int32(N))
    k = at
    for j in 1:N
        h = 0x0000
        for i in 1:N
            h += UInt16(linear_mem_load_u8(k)) | (UInt16(linear_mem_load_u8(k + n)) << 8)
            store32!(addr(tm, i, j), 0, lo + (hi - lo) * Float32(h) / 65535f0)
            k += Int32(1)
        end
    end
    height(i, j) = load32(addr(tm, mod1(i, N), mod1(j, N)), 0)
    k = at + Int32(2) * n
    for j in 1:N, i in 1:N
        shadow = Float32(linear_mem_load_u8(k)) / 255f0
        a = Float32(linear_mem_load_u8(k + n)) / 255f0
        k += Int32(1)
        # As in the script's build_world
        gx = (height(i + 1, j) - height(i - 1, j)) * 0.5f0
        gz = (height(i, j + 1) - height(i, j - 1)) * 0.5f0
        inv = 1f0 / sqrt(gx * gx + 1f0 + gz * gz)
        nx, ny, nz = -gx * inv, inv, -gz * inv
        diff = max(0f0, nx * MOON[1] + ny * MOON[2] + nz * MOON[3]) * shadow
        amb = 0.55f0 + 0.45f0 * ny
        p = addr(tm, i, j)
        store32!(p, 1, a * (0.20f0 * amb + 1.05f0 * diff))
        store32!(p, 2, a * (0.25f0 * amb + 1.08f0 * diff))
        store32!(p, 3, a * (0.42f0 * amb + 1.15f0 * diff))
        store32!(p, 4, nx); store32!(p, 5, nz)
    end
    return tm
end

# Makes the renderer for columns x0+1 to x0+w of a picture W by H, with its buffers after the world.
function make_renderer(scene::Scene, W::Int32, H::Int32, x0::Int32, w::Int32)::Renderer
    sw = w + Int32(2MARGIN)
    f = max(Float32(W), 1.2f0 * Float32(H)) / 2f0 / tan(deg2rad(70f0) / 2f0)
    cam = Camera(0f0, 0f0, 0f0, 0f0, 1f0, 1f0, 0f0, 0f0, Float32(H) / 2f0, f)
    at = (scene.free + Int32(63)) & ~Int32(63)
    n = H * sw
    total = Int32(4 * 12 + 3 * 4 + 1) * n + Int32(4) * H * w + Int32(64)
    linear_mem_ensure!(at + total)
    a1 = at; a2 = a1 + Int32(12) * n; a3 = a2 + Int32(12) * n; a4 = a3 + Int32(12) * n
    b1 = a4 + Int32(12) * n; b2 = b1 + Int32(4) * n; b3 = b2 + Int32(4) * n
    out = b3 + Int32(4) * n
    flags = out + Int32(4) * H * w
    aurora = Matrix{NTuple{4,Float32}}(undef, MAX_CROSS, Int(sw))
    for j in 1:Int(sw), i in 1:MAX_CROSS
        aurora[i, j] = (0f0, 0f0, 0f0, 0f0)
    end
    return Renderer(Int(sw), Int(H), Float32(W), Float32(W) / 2f0 - Float32(x0) + Float32(MARGIN),
                    MARGIN+1:MARGIN+Int(w), scene.world, cam, scene.flakes,
                    LinMat{RGBf}(a1, H, sw), LinMat{Float32}(b1, H, sw), LinMat{Bool}(flags, H, sw),
                    zero!(LinMat{RGBf}(a2, H, sw)), zero!(LinMat{Float32}(b2, H, sw)), LinMat{Float32}(b3, H, sw),
                    zeros(Int, Int(sw)), aurora, zeros(Int, Int(sw)),
                    LinMat{RGBf}(a3, H, sw), LinMat{RGBf}(a4, H, sw), out, Visible[], true)
end

# Reuses the aurora found in the column to the left.
function copy_aurora!(r::Renderer, col::Int)
    n = r.naurora[col-1]
    for i in 1:n
        r.aurora[i, col] = r.aurora[i, col-1]
    end
    r.naurora[col] = n
end

# Height alone, of the six numbers at each point of the ground.
@inline function sample_height(m::LinMat, x::Float32, z::Float32)
    xf = floor(x); zf = floor(z)
    fx = x - xf; fz = z - zf
    i0 = (unsafe_trunc(Int32, xf) & Int32(WORLD - 1)) + Int32(1); j0 = (unsafe_trunc(Int32, zf) & Int32(WORLD - 1)) + Int32(1)
    i1 = i0 == Int32(WORLD) ? Int32(1) : i0 + Int32(1); j1 = j0 == Int32(WORLD) ? Int32(1) : j0 + Int32(1)
    a = load32(addr(m, i0, j0), 0); b = load32(addr(m, i1, j0), 0)
    c = load32(addr(m, i0, j1), 0); d = load32(addr(m, i1, j1), 0)
    return (a * (1f0 - fx) + b * fx) * (1f0 - fz) + (c * (1f0 - fx) + d * fx) * fz
end

# Sideways box blur of the aurora, as a running sum.
function box_blur!(dst::LinMat{RGBf}, src::LinMat{RGBf}, rad::Int, dim::Int)
    h, w = size(src)
    n = 1f0 / Float32(2rad + 1)
    for y in 1:h
        acc = src[y, 1] * Float32(rad + 1)
        for k in 1:rad
            acc += src[y, min(1 + k, w)]
        end
        for x in 1:w
            dst[y, x] = acc * n
            acc += src[y, min(x + rad + 1, w)] - src[y, max(x - rad, 1)]
        end
    end
end
