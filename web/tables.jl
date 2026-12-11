# Curves looked up from tables, in place of the script's formulas.

const PATH = Float32[24 * sin(2π * 2z / WORLD) + 11 * sin(2π * 3z / WORLD + 1.3) + 4 * sin(2π * 7z / WORLD + 0.4) for z in 0:WORLD]
@inline function path_x(z::Float32)
    z = z - WF * floor(z / WF)
    i = clamp(unsafe_trunc(Int, z), 0, WORLD - 1)
    @inbounds return PATH[i+1] + (PATH[i+2] - PATH[i+1]) * (z - Float32(i))
end

# How far the sky has darkened from the horizon's color, from the sine of the height above it.
# The table is by the square root of the sine, as the sky darkens fastest near the horizon.
const SKY = Float32[clamp(asin((k / 1024)^2) / 0.7, 0, 1)^0.55 for k in 0:1024]
@inline function sky_shade(s::Float32)
    q = sqrt(clamp(s, 0f0, 1f0)) * 1024f0
    i = min(unsafe_trunc(Int, q), 1023)
    @inbounds return SKY[i+1] + (SKY[i+2] - SKY[i+1]) * (q - Float32(i))
end

const SINES = Float32[sin(2π * k / 1024) for k in 0:1023]
@inline quick_sin(x::Float32) = @inbounds SINES[(unsafe_trunc(Int32, x * (1024f0 / TAU)) & Int32(1023)) + 1]
