# zerovector
# ----------
VI.zerovector!(t::AbstractBlockTensorMap) = (zerovector!(parent(t)); t)
# blocks of temporaries belong to an allocator, and are kept until `tensorfree!`
function VI.zerovector!(t::SparseBlockTensorMap)
    istemp(t) ? foreach(zerovector!, nonzero_values(t)) : empty!(t.data)
    return t
end

# scale
# -----
function VI.scale!(t::AbstractBlockTensorMap, α::Number)
    foreach(Base.Fix2(scale!, α), nonzero_values(t))
    return t
end

VI.scale!(ty::AbstractBlockTensorMap, tx::AbstractBlockTensorMap, α::Number) =
    add!(ty, tx, α, Zero())

# add
# ---
function VI.add(ty::AbstractBlockTensorMap, tx::AbstractBlockTensorMap, α::Number, β::Number)
    S = TK.check_spacetype(ty, tx)
    space(ty) == space(tx) || throw(SpaceMismatch("$(space(ty)) ≠ $(space(tx))"))

    # result type defaults to TensorMap if the types don't match to avoid assymmetric
    # implementation via zerovector(ty, T) vs zerovector(tx, T)
    # This would give issues for example with DiagonalTensorMap + TensorMap
    T = VectorInterface.promote_add(ty, tx, α, β)
    tdst = if typeof(ty) === typeof(tx)
        similar(ty, T)
    else
        M = TK.promote_storagetype(TK.similarstoragetype(ty, T), TK.similarstoragetype(tx, T))
        if issparse(ty) && issparse(tx)
            sparseblocktensormaptype(S, numout(ty), numin(ty), M)(undef, space(ty))
        else
            blocktensormaptype(S, numout(ty), numin(ty), M)(undef, space(ty))
        end
    end

    return add!(scale!(tdst, ty, β), tx, α)
end

function VI.add!(ty::AbstractBlockTensorMap, tx::AbstractBlockTensorMap, α::Number, β::Number)
    space(ty) == space(tx) || throw(SpaceMismatch("$(space(ty)) ≠ $(space(tx))"))
    TC = scalartype(ty)
    α′ = _norm_alpha(TC, α)
    β′ = _norm_beta(TC, β)
    _scale_untouched!(ty, tx, β′)
    for (I, v) in nonzero_pairs(tx)
        _addblock!((y, γ) -> add!!(y, v, α′, γ), ty, I, β′)
    end
    return ty
end

# Normalize scalars to the destination scalartype to limit specialization explosion
# while preserving VectorInterface `One`/`Zero` singletons and wider scalar types.
@inline _norm_alpha(::Type{T}, α::One) where {T <: Number} = α
@inline _norm_alpha(::Type{T}, α::Zero) where {T <: Number} = α
@inline _norm_alpha(::Type{T}, α::Number) where {T <: Number} =
    promote_type(T, typeof(α)) === T ? convert(T, α) : α

@inline _norm_beta(::Type{T}, β::One) where {T <: Number} = β
@inline _norm_beta(::Type{T}, β::Zero) where {T <: Number} = β
@inline _norm_beta(::Type{T}, β::Number) where {T <: Number} =
    promote_type(T, typeof(β)) === T ? convert(T, β) : β

# blockwise updates
# -----------------
@inline function _addblock!(
        f, t::AbstractBlockTensorMap, I::CartesianIndex, β::Number = One(), allocator = nothing
    )
    t[I] = if haskey(t, I)
        f(t[I], β isa One ? β : (isone(β) ? One() : β))
    else
        f(newblock(t, I, allocator), Zero())
    end
    return t
end

function _scale_untouched!(
        t::AbstractBlockTensorMap, tsrc::AbstractTensorMap, β::Number, p::IndexTuple = ntuple(identity, numind(t))
    )
    (issparse(tsrc) && !isone(β)) || return t
    q = TT.invperm(p)
    istouched(I) = haskey(tsrc, CartesianIndex(TT.getindices(I.I, q)))
    if issparse(t) && iszero(β) && !istemp(t)
        filter!(istouched ∘ first, parent(t))
    else
        for (I, v) in nonzero_pairs(t)
            istouched(I) || (iszero(β) ? zerovector!(v) : scale!(v, β))
        end
    end
    return t
end

# inner
# -----
function VI.inner(x::AbstractBlockTensorMap, y::AbstractBlockTensorMap)
    space(x) == space(y) || throw(SpaceMismatch("$(space(x)) ≠ $(space(y))"))
    T = VI.promote_inner(x, y)
    # only entries that are nonzero in both contribute
    ks = if issparse(x) && issparse(y)
        intersect(nonzero_keys(x), nonzero_keys(y))
    else
        nonzero_keys(issparse(y) ? y : x)
    end
    return sum(ks; init = zero(T)) do I
        inner(x[I], y[I])
    end
end
