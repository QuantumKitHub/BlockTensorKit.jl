# Linear Algebra
# --------------
Base.:(+)(t::AbstractBlockTensorMap, t2::AbstractBlockTensorMap) = add(t, t2)
function Base.:(-)(t::AbstractBlockTensorMap, t2::AbstractBlockTensorMap)
    return add(t, t2, -one(scalartype(t)))
end
Base.:(*)(t::AbstractBlockTensorMap, α::Number) = scale(t, α)
Base.:(*)(α::Number, t::AbstractBlockTensorMap) = scale(t, α)
Base.:(/)(t::AbstractBlockTensorMap, α::Number) = scale(t, inv(α))
Base.:(\)(α::Number, t::AbstractBlockTensorMap) = scale(t, inv(α))

for TA in (:AbstractBlockTensorMap, :(TK.DiagonalTensorMap), :(TK.AdjointTensorMap), :TensorMap),
        TB in (:AbstractBlockTensorMap, :(TK.DiagonalTensorMap), :(TK.AdjointTensorMap), :TensorMap)
    (TA === :AbstractBlockTensorMap || TB === :AbstractBlockTensorMap) || continue
    @eval function TK.compose_dest(A::$TA, B::$TB)
        S = TK.check_spacetype(A, B)
        TC = TO.promote_contract(scalartype(A), scalartype(B), One)
        M = TK.promote_storagetype(TK.similarstoragetype(A, TC), TK.similarstoragetype(B, TC))
        TTC = if issparse(A) && issparse(B)
            sparseblocktensormaptype(S, numout(A), numin(B), M)
        else
            blocktensormaptype(S, numout(A), numin(B), M)
        end
        structure = codomain(A) ← domain(B)
        return TO.tensoralloc(TTC, structure, Val(false))
    end
end

# This is a generic implementation of `mul!` for BlockTensors that is used to make it easier
# to work with abstract element types, that might not support in-place operations.
# For now, the implementation might not be hyper-optimized, but the assumption is that we
# are in the limit where multiplying the individual elements is the bottleneck.
# With that in mind, we simply write the multiplication in terms of sparse tensors.
#
# To keep compilation cheap, only this method is specialized on the full tensor types.
# Viewing `A` and `B` as matrices of blocks (rows: codomain, columns: domain), `C = A * B` is a
# sparse matrix product: `_block_products` pairs the nonzero blocks on integer indices only, and
# `_mul_blocks!` only depends on the block types, not on the storage of `A` and `B` or the scalars.
function LinearAlgebra.mul!(
        C::AbstractBlockTensorMap, A::AbstractBlockTensorMap, B::AbstractBlockTensorMap,
        α::Number, β::Number,
    )
    compose(space(A), space(B)) == space(C) ||
        throw(SpaceMismatch(lazy"$(space(C)) ≠ $(space(A)) * $(space(B))"))

    scale!(C, β)

    blocksA, indsA = _nonzero_blocks(A)
    blocksB, indsB = _nonzero_blocks(B)
    m = prod(TT.getindices(size(A), codomainind(A)); init = 1) # block rows of A and C
    k = prod(TT.getindices(size(B), codomainind(B)); init = 1) # block columns of A, rows of B
    products = _block_products(indsA, indsB, m, k)
    _mul_blocks!(C, blocksA, blocksB, products, _blasscalar(α))
    return C
end

# nonzero blocks of `t` and their linear indices in `CartesianIndices(size(t))`
_nonzero_blocks(t::BlockTensorMap) = vec(t.data), Base.OneTo(length(t.data))
function _nonzero_blocks(t::SparseBlockTensorMap)
    L = LinearIndices(size(t))
    return collect(values(t.data)), Int[L[I] for I in keys(t.data)]
end
function _nonzero_blocks(t::AbstractBlockTensorMap)
    keys = vec(collect(nonzero_keys(t)))
    return map(I -> t[I], keys), LinearIndices(size(t))[keys]
end

# All products `A[i, l] * B[l, j]` of nonzero blocks, as (position in `blocksA`, position in
# `blocksB`, linear index of `C[i, j]`), ordered by `l`. `indsA` and `indsB` are the linear
# indices of the blocks in the `m × k` matrix `A` and the `k × n` matrix `B`.
function _block_products(indsA::AbstractVector{Int}, indsB::AbstractVector{Int}, m::Int, k::Int)
    startA, groupA = _group_by(I -> (I - 1) ÷ m + 1, indsA, k) # by column of A
    startB, groupB = _group_by(I -> (I - 1) % k + 1, indsB, k) # by row of B
    count = 0
    for l in 1:k
        count += (startA[l + 1] - startA[l]) * (startB[l + 1] - startB[l])
    end
    products = Vector{NTuple{3, Int}}(undef, count)
    n = 0
    for l in 1:k, pA in startA[l]:(startA[l + 1] - 1), pB in startB[l]:(startB[l + 1] - 1)
        a, b = groupA[pA], groupB[pB]
        i = (indsA[a] - 1) % m + 1
        j = (indsB[b] - 1) ÷ k + 1
        products[n += 1] = (a, b, i + m * (j - 1))
    end
    return products
end

# Group the positions of `inds` by `key(I) ∈ 1:k`, keeping their order (a counting sort):
# group `l` is `group[start[l]:(start[l + 1] - 1)]`.
function _group_by(key, inds::AbstractVector{Int}, k::Int)
    start = zeros(Int, k + 1)
    for I in inds
        start[key(I) + 1] += 1
    end
    start[1] = 1
    cumsum!(start, start)
    group = Vector{Int}(undef, length(inds))
    next = start[1:k]
    for (p, I) in enumerate(inds)
        l = key(I)
        group[next[l]] = p
        next[l] += 1
    end
    return start, group
end

# Loop over the block products, compiled once per block type. All blocks of a dense `C` are
# present and are updated in place.
@noinline function _mul_blocks!(C::BlockTensorMap, blocksA, blocksB, products, α::Number)
    for (a, b, c) in products
        C.data[c] = _mul!!(C.data[c], blocksA[a], blocksB[b], α, One())
    end
    return C
end
@noinline function _mul_blocks!(C::AbstractBlockTensorMap, blocksA, blocksB, products, α::Number)
    inds = CartesianIndices(size(C))
    for (a, b, c) in products
        increasemulindex!(C, blocksA[a], blocksB[b], α, One(), inds[c])
    end
    return C
end

@inline function increasemulindex!(
        C::AbstractBlockTensorMap, A::AbstractTensorMap, B::AbstractTensorMap,
        α::Number, β::Number, I,
    )
    return if haskey(C, I)
        C[I] = _mul!!(C[I], A, B, α, β)
    elseif istemp(C)
        C[I] = _mul!!(newblock(C, I), A, B, α, Zero())
    else
        C[I] = _mul!!(nothing, A, B, α, β)
    end
end

_mul!!(::Nothing, A, B, α::Number, β::Number) = scale!!(A * B, α)
_mul!!(::Nothing, A, B, α::Bool, β::Number) = α ? A * B : scale!!(A * B, α)
_mul!!(C, A, B, α::Number, β::Number) = add!!(C, A * B, α, β)
const _TM_CAN_MUL = Union{
    TensorMap, AdjointTensorMap{<:Any, <:Any, <:Any, <:Any, <:TensorMap}, BraidingTensor,
}
function _mul!!(C::_TM_CAN_MUL, A::_TM_CAN_MUL, B::_TM_CAN_MUL, α::Number, β::Number)
    return mul!(C, A, B, _blasscalar(α), _blasscalar(β))
end

# `LinearAlgebra` cannot handle `One`/`Zero`, which carry the same meaning as `true`/`false`
# TODO: remove once `VectorInterface` implements the full `Number` interface for these
_blasscalar(α::Number) = α
_blasscalar(::One) = true
_blasscalar(::Zero) = false
# TODO: optimize other implementations

# ensure that mixes with AbstractBlockTensorMap and AbstractTensorMap behave as expected:
for (TC, TA, TB) in Iterators.product(
        Iterators.repeated((:AbstractTensorMap, :AbstractBlockTensorMap), 3)...
    )
    (:AbstractBlockTensorMap ∉ (TC, TA, TB) || all(==(:AbstractBlockTensorMap), (TC, TA, TB))) && continue
    @eval function LinearAlgebra.mul!(C::$TC, A::$TA, B::$TB, α::Number, β::Number)
        A′ = A isa AbstractBlockTensorMap ? A : convert(BlockTensorMap, A)
        B′ = B isa AbstractBlockTensorMap ? B : convert(BlockTensorMap, B)
        if C isa AbstractBlockTensorMap
            return mul!(C, A′, B′, α, β)
        else
            C′ = convert(BlockTensorMap, C)
            C′ = mul!(C′, A′, B′, α, β)
            return only(C′)
        end
    end
end

function LinearAlgebra.norm(tA::AbstractBlockTensorMap, p::Real = 2)
    vals = nonzero_values(tA)
    isempty(vals) && return norm(zero(scalartype(tA)), p)
    return LinearAlgebra.norm(map(Base.Fix2(norm, p), vals), p)
end

function Base.:(==)(t1::AbstractBlockTensorMap, t2::AbstractBlockTensorMap)
    space(t1) == space(t2) || return false
    for I in nonzero_keys(t1)
        v1 = t1[I]
        (haskey(t2, I) ? v1 == t2[I] : iszero(norm(v1))) || return false
    end
    if issparse(t1)
        for I in nonzero_keys(t2)
            haskey(t1, I) || iszero(norm(t2[I])) || return false
        end
    end
    return true
end

function LinearAlgebra.tr(t::AbstractBlockTensorMap)
    domain(t) == codomain(t) ||
        throw(SpaceMismatch("Trace of a tensor only exist when domain == codomain"))
    s = zero(scalartype(t)) * zero(TK.dimscalartype(sectortype(t)))
    for I in nonzero_keys(t)
        TT.getindices(I.I, codomainind(t)) == TT.getindices(I.I, domainind(t)) && (s += tr(t[I]))
    end
    return s
end

for f in (:real, :imag)
    @eval function Base.$f(t::AbstractBlockTensorMap)
        if isreal(sectortype(spacetype(t)))
            TT = Base.promote_op($f, eltype(t))
            t′ = similar(t, TT)
            @inbounds for (k, v) in nonzero_pairs(t)
                t′[k] = $f(v)
            end
            return t′
        else
            msg = "`$f` has not been implemented for `BlockTensorMap{$(spacetype(t))}`."
            throw(ArgumentError(msg))
        end
    end
end

function TK.:(⊗)(t1::AbstractBlockTensorMap, t2::AbstractBlockTensorMap)
    (S = spacetype(t1)) === spacetype(t2) ||
        throw(SpaceMismatch("spacetype(t1) ≠ spacetype(t2)"))
    pA = ((codomainind(t1)..., TT.reverse(domainind(t1))...), ())
    pB = ((), (codomainind(t2)..., TT.reverse(domainind(t2))...))
    pAB = (
        (codomainind(t1)..., (codomainind(t2) .+ numind(t1))...),
        (
            TT.reverse(domainind(t1) .+ numout(t1))...,
            TT.reverse(domainind(t2) .+ (numind(t1) + numout(t2)))...,
        ),
    )
    return tensorproduct(t1, pA, false, t2, pB, false, pAB)
end

function LinearAlgebra.isposdef!(t::AbstractBlockTensorMap)
    domain(t) == codomain(t) ||
        throw(SpaceMismatch("`isposdef` requires domain and codomain to be the same"))
    InnerProductStyle(spacetype(t)) === EuclideanInnerProduct() || return false
    for (c, b) in TK.blocks(t)
        isposdef!(b) || return false
    end
    return true
end

function LinearAlgebra.lmul!(D::DiagonalTensorMap, t::AbstractBlockTensorMap)
    domain(D) == codomain(t) || throw(SpaceMismatch())
    TensorKit.foreachblock(t, D) do c, (tblock, Dblock)
        tblock′ = lmul!(Dblock, copy_dense!(similar_dense(tblock), tblock))
        tblock === tblock′ || copy_blocks!(tblock, tblock′)
        return tblock
    end
    return t
end

function LinearAlgebra.rmul!(t::AbstractBlockTensorMap, D::DiagonalTensorMap)
    codomain(D) == domain(t) || throw(SpaceMismatch())
    TensorKit.foreachblock(t, D) do c, (tblock, Dblock)
        tblock′ = rmul!(copy_dense!(similar_dense(tblock), tblock), Dblock)
        tblock === tblock′ || copy_blocks!(tblock, tblock′)
        return tblock
    end
    return t
end
