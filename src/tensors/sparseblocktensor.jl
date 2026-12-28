"""
    struct SparseBlockTensorMap{TT<:AbstractTensorMap{E,S,N₁,N₂}} <: AbstractBlockTensorMap{E,S,N₁,N₂}

Sparse `SparseBlockTensorMap` type that stores tensors of type `TT` in a sparse dictionary.
Temporaries of TensorOperations are marked by `istemp`, as their blocks are obtained from and
released to the allocator of the operation.
"""
struct SparseBlockTensorMap{TT <: AbstractTensorMap, E, S, N₁, N₂, N} <:
    AbstractBlockTensorMap{E, S, N₁, N₂}
    data::Dict{CartesianIndex{N}, TT}
    space::TensorMapSumSpace{S, N₁, N₂}
    istemp::Bool

    # uninitialized constructor
    function SparseBlockTensorMap{TT, E, S, N₁, N₂, N}(
            ::UndefBlocksInitializer, space::TensorMapSumSpace{S, N₁, N₂}; istemp::Bool = false
        ) where {E, S, N₁, N₂, N, TT <: AbstractTensorMap{E, S, N₁, N₂}}
        @assert N₁ + N₂ == N "SparseBlockTensorMap: data has wrong number of dimensions"
        data = Dict{CartesianIndex{N}, TT}()
        return new{TT, E, S, N₁, N₂, N}(data, space, istemp)
    end

    # constructor from data
    function SparseBlockTensorMap{TT, E, S, N₁, N₂, N}(
            data::Dict{CartesianIndex{N}, TT}, space::TensorMapSumSpace{S, N₁, N₂}
        ) where {E, S, N₁, N₂, N, TT <: AbstractTensorMap{E, S, N₁, N₂}}
        @assert N₁ + N₂ == N "SparseBlockTensorMap: data has wrong number of dimensions"
        return new{TT, E, S, N₁, N₂, N}(data, space, false)
    end
end

function SparseBlockTensorMap{TT, E, S, N₁, N₂, N}(
        ::UndefInitializer, space::TensorMapSumSpace{S, N₁, N₂}
    ) where {E, S, N₁, N₂, N, TT <: AbstractTensorMap{E, S, N₁, N₂}}
    return SparseBlockTensorMap{TT, E, S, N₁, N₂, N}(undef_blocks, space)
end

# uninitialized constructor
function SparseBlockTensorMap{TT}(
        ::Union{UndefBlocksInitializer, UndefInitializer}, space::TensorMapSumSpace{S, N₁, N₂};
        kwargs...
    ) where {E, S, N₁, N₂, TT <: AbstractTensorMap{E, S, N₁, N₂}}
    N = N₁ + N₂
    return SparseBlockTensorMap{TT, E, S, N₁, N₂, N}(undef_blocks, space; kwargs...)
end

# constructor from data
function SparseBlockTensorMap{TT}(
        data::Dict{CartesianIndex{N}, TT}, space::TensorMapSumSpace{S, N₁, N₂}
    ) where {E, S, N₁, N₂, N, TT <: AbstractTensorMap{E, S, N₁, N₂}}
    return SparseBlockTensorMap{TT, E, S, N₁, N₂, N}(data, space)
end
function SparseBlockTensorMap(
        data::Dict{CartesianIndex{N}, TT}, space::TensorMapSumSpace{S, N₁, N₂}
    ) where {E, S, N₁, N₂, N, TT <: AbstractTensorMap{E, S, N₁, N₂}}
    return SparseBlockTensorMap{TT}(data, space)
end

function sparseblocktensormaptype(::Type{S}, N₁::Int, N₂::Int, ::Type{T}) where {S, T}
    TT = tensormaptype(S, N₁, N₂, T)
    return SparseBlockTensorMap{TT}
end
function sparseblocktensormaptype(
        ::Type{SumSpace{S}}, N₁::Int, N₂::Int, ::Type{T}
    ) where {S, T}
    TT = tensormaptype(S, N₁, N₂, T)
    return SparseBlockTensorMap{TT}
end

# Constructors
# ------------
function SparseBlockTensorMap{TT}(
        data::Union{Array{TT}, UndefInitializer, UndefBlocksInitializer},
        codom::ProductSumSpace, dom::ProductSumSpace,
    ) where {TT}
    return SparseBlockTensorMap{TT}(data, codom ← dom)
end

# AbstractBlockTensorMap -> SparseBlockTensorMap
function SparseBlockTensorMap(t::AbstractBlockTensorMap)
    t isa SparseBlockTensorMap && return t # TODO: should this copy?
    tdst = SparseBlockTensorMap{eltype(t)}(undef_blocks, space(t))
    for (I, v) in nonzero_pairs(t)
        tdst[I] = v
    end
    return tdst
end

# AbstractTensorMap -> SparseBlockTensorMap
function SparseBlockTensorMap(t::AbstractTensorMap, space::TensorMapSumSpace)
    TT = tensormaptype(spacetype(t), numout(t), numin(t), storagetype(t))
    return _copy_subblocks!(SparseBlockTensorMap{TT}(undef_blocks, space), t)
end

# Utility constructors
# --------------------

"""
    spzeros(T::Type, W::TensorMapSumSpace)
    spzeros(T, W, nonzero_inds)

Construct a sparse blocktensor with entries compatible with type `T` and space `W`.
By default, the tensor will be empty, but nonzero entries can be specified by passing a tuple of indices `nonzero_inds`.
"""
spzeros(W::TensorMapSumSpace, args...) = spzeros(Float64, W, args...)
function spzeros(T::Type, cod::TensorSumSpace, dom::TensorSumSpace = one(cod), args...)
    return spzeros(T, cod ← dom, args...)
end
function spzeros(
        T::Type, cod::TensorSumSpace, nonzero_inds::AbstractVector{<:CartesianIndex}
    )
    return spzeros(T, cod, one(cod), nonzero_inds)
end
function spzeros(
        ::Type{T}, W::TensorMapSumSpace, nonzero_inds = CartesianIndex{numind(W)}[]
    ) where {T}
    TT = sparseblocktensormaptype(spacetype(W), numout(W), numin(W), T)
    tdst = TT(undef_blocks, W)
    @inbounds for I in nonzero_inds
        tdst[I] = tdst[I]
    end
    return tdst
end

"""
    sprand([rng], T::Type, W::TensorMapSumSpace, p::Real)

Construct a sparse blocktensor with entries compatible with type `T` and space `W`.
Each entry is nonzero with probability `p`.
"""
sprand(V::TensorMapSumSpace, p::Real) = sprand(Random.default_rng(), Float64, V, p)
sprand(rng::Random.AbstractRNG, V::TensorMapSumSpace, p::Real) = sprand(rng, Float64, V, p)
sprand(T::Type, V::TensorMapSumSpace, p::Real) = sprand(Random.default_rng(), T, V, p)
sprand(V::TensorSumSpace, p::Real) = sprand(Random.default_rng(), Float64, V ← one(V), p)
function sprand(rng::Random.AbstractRNG, V::TensorSumSpace, p::Real)
    return sprand(rng, Float64, V ← one(V), p)
end
sprand(T::Type, V::TensorSumSpace, p::Real) = sprand(Random.default_rng(), T, V ← one(V), p)
function sprand(rng::Random.AbstractRNG, T::Type, V::TensorSumSpace, p::Real)
    return sprand(rng, T, V ← one(V), p)
end
function sprand(T::Type, cod::TensorSumSpace, dom::TensorSumSpace, p::Real)
    return sprand(Random.default_rng(), T, cod ← dom, p)
end
function sprand(
        rng::Random.AbstractRNG, T::Type, cod::TensorSumSpace, dom::TensorSumSpace, p::Real
    )
    return sprand(rng, T, cod ← dom, p)
end
function sprand(
        rng::Random.AbstractRNG, ::Type{T}, V::TensorMapSumSpace, p::Real
    ) where {T <: Number}
    TT = sparseblocktensormaptype(spacetype(V), numout(V), numin(V), T)
    t = TT(undef_blocks, V)
    @inbounds for I in eachindex(t)
        if rand() < p
            t[I] = rand!(rng, t[I])
        end
    end
    return t
end

# Properties
# ----------
TK.space(t::SparseBlockTensorMap) = t.space
VI.scalartype(::Type{<:SparseBlockTensorMap{TT}}) where {TT} = scalartype(TT)

Base.parent(t::SparseBlockTensorMap) = SparseTensorArray(t.data, space(t))
Base.eltype(::Type{<:SparseBlockTensorMap{TT}}) where {TT} = TT

# handle this separately because the storagetype of `AbstractTensorMap` is
# *always* Vector no matter the actual data storage type
TK.storagetype(t::SparseBlockTensorMap{AbstractTensorMap{E, S, N₁, N₂}}) where {E, S, N₁, N₂} =
    mapreduce(TK.storagetype, TK.promote_storagetype, nonzero_values(t); init = TK.storagetype(eltype(t)))

issparse(::SparseBlockTensorMap) = true
nonzero_keys(t::SparseBlockTensorMap) = keys(t.data)
nonzero_values(t::SparseBlockTensorMap) = values(t.data)
nonzero_pairs(t::SparseBlockTensorMap) = pairs(t.data)
nonzero_length(t::SparseBlockTensorMap) = length(t.data)

# Utility
# -------
function Base.delete!(t::SparseBlockTensorMap, I::CartesianIndex)
    delete!(t.data, I)
    return t
end
function Base.delete!(t::SparseBlockTensorMap{TT}, I::Vararg{Int, N}) where {TT, N}
    return delete!(t, CartesianIndex(I...))
end

# Blocks of missing entries are detached zeros, so the in-place fillers that write through
# `blocks` first store the (nonempty) entries they write to.
function storeentries!(t::SparseBlockTensorMap, keep = Returns(true))
    for (I, V) in pairs(eachspace(t))
        !haskey(t, I) && dim(V) > 0 && keep(I) && (t[I] = zerovector!(newblock(t, I)))
    end
    return t
end
# the entries that overlap the diagonal of a block, i.e. the ones `one!` writes nonzeros to
function diagonalentries(t::SparseBlockTensorMap)
    inds = reshape(collect(eachindex(IndexCartesian(), t)), :, prod(TT.getindices(size(t), domainind(t))))
    entries = Set{eltype(inds)}()
    for c in blocksectors(t)
        rows = cumsum(pushfirst!(_blockdims(codomain(t), c), 0))
        cols = cumsum(pushfirst!(_blockdims(domain(t), c), 0))
        for j in axes(inds, 2), i in axes(inds, 1)
            max(rows[i], cols[j]) < min(rows[i + 1], cols[j + 1]) && push!(entries, inds[i, j])
        end
    end
    return entries
end

Base.fill!(t::SparseBlockTensorMap, value::Number) =
    iszero(value) ? zerovector!(t) : invoke(fill!, Tuple{AbstractTensorMap, Number}, storeentries!(t), value)
for f in (:(TK.one!), :(TK.isomorphism!), :(TK.isometry!))
    @eval function $f(t::SparseBlockTensorMap)
        diagonal = diagonalentries(t)
        invoke($f, Tuple{AbstractTensorMap}, storeentries!(t, in(diagonal)))
        istemp(t) || filter!(in(diagonal) ∘ first, t.data)
        return t
    end
end
for f in (:(Random.rand!), :(Random.randn!), :(Random.randexp!), :(TK.randisometry!))
    @eval $f(rng::Random.AbstractRNG, t::SparseBlockTensorMap) =
        invoke($f, Tuple{Random.AbstractRNG, AbstractTensorMap}, rng, storeentries!(t))
end

# blocks of temporaries are obtained from (and released to) the allocator of the operation,
# so kernels without allocator cannot add them
istemp(t::AbstractBlockTensorMap) = false
istemp(t::SparseBlockTensorMap) = t.istemp

_alloc_block(::Type{TT}, V, istemp::Val, allocator) where {TT} =
    TO.tensoralloc(TT, V, istemp, allocator)
_alloc_block(::Type{TT}, V, istemp::Val, allocator) where {TT <: AdjointTensorMap} =
    adjoint(TO.tensoralloc(TK.parenttype(TT), adjoint(V), istemp, allocator))

function newblock(t::AbstractBlockTensorMap, I::CartesianIndex, allocator = nothing)
    V = eachspace(t)[I]
    istemp(t) || return _alloc_block(eltype(t), V, Val(false), something(allocator, TO.DefaultAllocator()))
    isnothing(allocator) &&
        throw(ArgumentError("cannot add block $I to a temporary without its allocator"))
    return _alloc_block(eltype(t), V, Val(true), allocator)
end

# Show
# ----
function Base.showarg(io::IO, t::SparseBlockTensorMap, toplevel::Bool)
    !toplevel && print(io, "::")
    print(io, TK.type_repr(typeof(t)))
    return nothing
end

function TK.type_repr(::Type{SparseBlockTensorMap{T, E, S, N₁, N₂, N}}) where {T, E, S, N₁, N₂, N}
    return "SparseBlockTensorMap{" * join((TK.type_repr(T), E, TK.type_repr(S), N₁, N₂, N), ", ") * "}"
end
