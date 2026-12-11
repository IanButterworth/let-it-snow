# ---- What JavaScript calls ----

# Draws a frame, and returns the address of the finished strip: 32 bits a pixel, column by column.
function frame!(r::Renderer, dist::Float64, time::Float64, dt::Float64, moving::Bool)::Int32
    t = Float32(time)
    cam = r.cam
    ox, oy, oz = cam.x, cam.y, cam.z
    update_camera!(r, dist, t, Float32(dt))
    moving && !r.first && update_flakes!(r, wrapd(cam.x - ox), cam.y - oy, wrapd(cam.z - oz), Float32(min(dt, 1.0)), t)
    r.first = false
    fill!(r.obj, false)
    draw_terrain!(r, t)
    draw_sky!(r, t)
    collect_visible!(r)
    xs = r.inner
    for k in r.world.lanterns
        light_pool!(r, k, xs)
    end
    for v in r.vis
        draw_object!(r, v, xs, t)
    end
    composite_objects!(r, xs)
    draw_headlight!(r, xs)
    draw_flakes!(r, xs)
    p = r.out
    for col in xs, row in 1:r.H
        c = r.img[row, col]
        linear_mem_store_i32!(p, (pack(c.r) | (pack(c.g) << 10) | (pack(c.b) << 20)) % Int32)
        p += Int32(4)
    end
    return r.out
end

# 10 bits, as the square root of brightnesses up to 8. The GPU adds bloom and tone mapping later.
@inline pack(x::Float32) = unsafe_trunc(Int32, sqrt(clamp(x * 0.125f0, 0f0, 1f0)) * 1023f0 + 0.5f0)

reserve(n::Int32)::Int32 = linear_mem_ensure!(n)

# Carries the camera over when the picture changes size.
function resume!(r::Renderer, old::Renderer)
    r.cam.x = old.cam.x; r.cam.y = old.cam.y; r.cam.z = old.cam.z; r.cam.pitch = old.cam.pitch
    r.first = old.first
    return nothing
end
