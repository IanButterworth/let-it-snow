# What the browser version replaces in snow.jl. Each web worker runs its own copy of the compiled
# code, and draws one vertical strip of the picture.

using WasmTarget: linear_mem_ensure!, linear_mem_load_f32, linear_mem_store_f32!, linear_mem_load_u8,
                  linear_mem_store_u8!, linear_mem_load_u16, linear_mem_load_i32, linear_mem_store_i32!,
                  linear_mem_fill_u8!

macro threads(args...)   # each worker has one thread
    esc(last(args))
end

# A matrix in Wasm's linear memory. The garbage-collected heap would allocate every color on its own.
struct LinMat{T} <: AbstractMatrix{T}
    base::Int32
    h::Int32; w::Int32
end
Base.size(m::LinMat) = (Int(m.h), Int(m.w))
nbytes(::Type{Bool}) = 1
nbytes(::Type{Float32}) = 4
nbytes(::Type{RGB{Float32}}) = 12
nbytes(::Type{NTuple{6,Float32}}) = 24
nbytes(m::LinMat{T}) where {T} = Int(m.h) * Int(m.w) * nbytes(T)

@inline addr(m::LinMat{T}, i, j) where {T} =
    m.base + (((i % Int32) - Int32(1)) + ((j % Int32) - Int32(1)) * m.h) * (nbytes(T) % Int32)
@inline load32(a, k) = linear_mem_load_f32(a + Int32(4k))
@inline store32!(a, k, x) = linear_mem_store_f32!(a + Int32(4k), x)

@inline Base.getindex(m::LinMat{Float32}, i::Integer, j::Integer) = linear_mem_load_f32(addr(m, i, j))
@inline Base.setindex!(m::LinMat{Float32}, x::Float32, i::Integer, j::Integer) = linear_mem_store_f32!(addr(m, i, j), x)
@inline Base.getindex(m::LinMat{Bool}, i::Integer, j::Integer) = linear_mem_load_u8(addr(m, i, j)) != 0x00
@inline Base.setindex!(m::LinMat{Bool}, x::Bool, i::Integer, j::Integer) = linear_mem_store_u8!(addr(m, i, j), x ? 0x01 : 0x00)
@inline function Base.getindex(m::LinMat{RGB{Float32}}, i::Integer, j::Integer)
    a = addr(m, i, j)
    return RGB{Float32}(load32(a, 0), load32(a, 1), load32(a, 2))
end
@inline function Base.setindex!(m::LinMat{RGB{Float32}}, c::RGB{Float32}, i::Integer, j::Integer)
    a = addr(m, i, j)
    store32!(a, 0, c.r); store32!(a, 1, c.g); store32!(a, 2, c.b)
    return c
end

# `m[rows, col] .= x`
struct Column{T}
    m::LinMat{T}
    rows::UnitRange{Int}
    col::Int
end
@inline Base.dotview(m::LinMat, rows::UnitRange{Int}, col::Int) = Column(m, rows, col)
@inline scalar(x) = x
@inline scalar(x::Ref) = x[]
@inline function Base.materialize!(c::Column, bc::Base.Broadcast.Broadcasted)
    x = scalar(bc.args[1])
    for row in c.rows
        c.m[row, c.col] = x
    end
end
@inline function Base.materialize!(c::Column, x::Union{Float32,RGB{Float32}})
    for row in c.rows
        c.m[row, c.col] = x
    end
end
function Base.fill!(m::LinMat{Bool}, x::Bool)
    linear_mem_fill_u8!(m.base, x ? 0x01 : 0x00, Int32(nbytes(m)))
end
function zero!(m::LinMat)
    linear_mem_fill_u8!(m.base, 0x00, Int32(nbytes(m)))
    return m
end
