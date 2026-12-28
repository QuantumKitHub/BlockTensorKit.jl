using MatrixAlgebraKit
using MatrixAlgebraKit: AbstractAlgorithm, YALAPACK.BlasMat, Algorithm
import MatrixAlgebraKit as MAK

# Type piracy for defining the MAK rules on BlockArrays!
# -----------------------------------------------------
for f in
    [
        :svd_compact, :svd_full, :svd_vals,
        :qr_compact, :qr_full, :qr_null,
        :lq_compact, :lq_full, :lq_null,
        :eig_full, :eig_vals, :eigh_full, :eigh_vals,
        :left_polar, :right_polar,
        :project_hermitian, :project_antihermitian, :project_isometric,
    ]
    f! = Symbol(f, :!)
    @eval MAK.default_algorithm(::typeof($f!), ::Type{T}; kwargs...) where {T <: AbstractBlockTensorMap} =
        MAK.default_algorithm($f!, eltype(T); kwargs...)
end

for f! in (
        :qr_compact!, :qr_full!, :lq_compact!, :lq_full!,
        :eig_full!, :eigh_full!, :svd_compact!, :svd_full!,
        :left_polar!, :right_polar!,
    )
    @eval function MAK.$f!(t::AbstractBlockTensorMap, F, alg::AbstractAlgorithm)
        TensorKit.foreachblock(t, F...) do _, (tblock, Fblocks...)
            Fblocks′ = MAK.$f!(copy_dense!(similar_dense(tblock), tblock), alg)
            # deal with the case where the output is not in-place
            for (b′, b) in zip(Fblocks′, Fblocks)
                b === b′ || copy_blocks!(b, b′)
            end
            return nothing
        end
        return F
    end
end

# Handle these separately because single output instead of tuple
for f! in (
        :qr_null!, :lq_null!,
        :svd_vals!, :eig_vals!, :eigh_vals!,
        :project_hermitian!, :project_antihermitian!, :project_isometric!,
    )
    @eval function MAK.$f!(t::AbstractBlockTensorMap, N, alg::AbstractAlgorithm)
        TensorKit.foreachblock(t, N) do _, (tblock, Nblock)
            Nblock′ = MAK.$f!(copy_dense!(similar_dense(tblock), tblock), alg)
            # deal with the case where the output is not the same as the input
            Nblock === Nblock′ || copy_blocks!(Nblock, Nblock′)
            return nothing
        end
        return N
    end
end

# Default algorithm
# -----------------
# Needed for disambiguation
for f in [
        :lq_full, :lq_compact, :lq_null,
        :qr_full, :qr_compact, :qr_null,
        :schur_full, :schur_vals,
        :eig_full, :eig_vals, :eig_trunc, :eig_trunc_no_error,
        :eigh_full, :eigh_vals, :eigh_trunc, :eigh_trunc_no_error,
        :svd_full, :svd_compact, :svd_trunc, :svd_trunc_no_error, :svd_vals,
        :left_polar, :right_polar,
        :left_orth, :right_orth, :left_null, :right_null,
        :project_hermitian, :project_antihermitian, :project_isometric,
    ]
    f! = Symbol(f, :!)
    @eval MAK.$f!(t::AbstractBlockTensorMap, alg::DefaultAlgorithm) =
        MAK.$f!(t, MAK.select_algorithm(MAK.$f!, t, nothing; alg.kwargs...))
    @eval MAK.$f!(t::AbstractBlockTensorMap, out, alg::DefaultAlgorithm) =
        MAK.$f!(t, out, MAK.select_algorithm(MAK.$f!, t, nothing; alg.kwargs...))
end

# specializations until fixes in base packages:
# - `similar(::MulAdd{<:AbstractBlockLayout,...})` hardcodes `Array` blocks, so `A' * A` on
#   non-CPU blocks mixes host and device storage (JuliaArrays/BlockArrays.jl#215).
# - `MAK.diagview` silently does not alias into a `BlockMatrix`, so subtracting the identity there is a no-op.
# Densifying sidesteps both, and preserves the storage type of the blocks.
function MAK.is_left_isometric(A::BlockMatrix; kwargs...)
    return MAK.is_left_isometric(copy_dense!(similar_dense(A), A); kwargs...)
end
function MAK.is_right_isometric(A::BlockMatrix; kwargs...)
    return MAK.is_right_isometric(copy_dense!(similar_dense(A), A); kwargs...)
end

# Make sure sparse blocktensormaps have dense outputs
function MAK.initialize_output(::typeof(qr_full!), t::AbstractBlockTensorMap, ::AbstractAlgorithm)
    V_Q = ⊕(fuse(codomain(t)))
    Q = dense_similar(t, codomain(t) ← V_Q)
    R = dense_similar(t, V_Q ← domain(t))
    return Q, R
end
function MAK.initialize_output(::typeof(qr_compact!), t::AbstractBlockTensorMap, ::AbstractAlgorithm)
    V_Q = infimum(fuse(codomain(t)), fuse(domain(t)))
    Q = dense_similar(t, codomain(t) ← V_Q)
    R = dense_similar(t, V_Q ← domain(t))
    return Q, R
end
function MAK.initialize_output(::typeof(qr_null!), t::AbstractBlockTensorMap, ::AbstractAlgorithm)
    V_Q = infimum(fuse(codomain(t)), fuse(domain(t)))
    V_N = ⊖(fuse(codomain(t)), V_Q)
    N = dense_similar(t, codomain(t) ← V_N)
    return N
end

function MAK.initialize_output(::typeof(lq_full!), t::AbstractBlockTensorMap, ::AbstractAlgorithm)
    V_Q = ⊕(fuse(domain(t)))
    L = dense_similar(t, codomain(t) ← V_Q)
    Q = dense_similar(t, V_Q ← domain(t))
    return L, Q
end
function MAK.initialize_output(::typeof(lq_compact!), t::AbstractBlockTensorMap, ::AbstractAlgorithm)
    V_Q = infimum(fuse(codomain(t)), fuse(domain(t)))
    L = dense_similar(t, codomain(t) ← V_Q)
    Q = dense_similar(t, V_Q ← domain(t))
    return L, Q
end
function MAK.initialize_output(::typeof(lq_null!), t::AbstractBlockTensorMap, ::AbstractAlgorithm)
    V_Q = infimum(fuse(codomain(t)), fuse(domain(t)))
    V_N = ⊖(fuse(domain(t)), V_Q)
    N = dense_similar(t, V_N ← domain(t))
    return N
end

function MAK.initialize_output(::typeof(left_polar!), t::AbstractBlockTensorMap, ::AbstractAlgorithm)
    W = dense_similar(t, space(t))
    P = dense_similar(t, domain(t) ← domain(t))
    return W, P
end

function MAK.initialize_output(::typeof(right_polar!), t::AbstractBlockTensorMap, ::AbstractAlgorithm)
    P = dense_similar(t, codomain(t) ← codomain(t))
    Wᴴ = dense_similar(t, space(t))
    return P, Wᴴ
end

function MAK.initialize_output(::typeof(eigh_full!), t::AbstractBlockTensorMap, ::AbstractAlgorithm)
    V_D = ⊕(fuse(domain(t)))
    T = real(scalartype(t))
    D = TK.similar_diagonal(t, T, V_D)
    V = dense_similar(t, codomain(t) ← V_D)
    return D, V
end

function MAK.initialize_output(::typeof(eig_full!), t::AbstractBlockTensorMap, ::AbstractAlgorithm)
    V_D = ⊕(fuse(domain(t)))
    Tc = complex(scalartype(t))
    D = TK.similar_diagonal(t, Tc, V_D)
    V = dense_similar(t, Tc, codomain(t) ← V_D)
    return D, V
end

function MAK.initialize_output(::typeof(svd_full!), t::AbstractBlockTensorMap, ::AbstractAlgorithm)
    V_cod = ⊕(fuse(codomain(t)))
    V_dom = ⊕(fuse(domain(t)))
    U = dense_similar(t, codomain(t) ← V_cod)
    S = similar(t, real(scalartype(t)), V_cod ← V_dom)
    Vᴴ = dense_similar(t, V_dom ← domain(t))
    return U, S, Vᴴ
end
function MAK.initialize_output(::typeof(svd_compact!), t::AbstractBlockTensorMap, ::AbstractAlgorithm)
    V_cod = V_dom = infimum(fuse(codomain(t)), fuse(domain(t)))
    U = dense_similar(t, codomain(t) ← V_cod)
    S = TK.similar_diagonal(t, real(scalartype(t)), V_cod)
    Vᴴ = dense_similar(t, V_dom ← domain(t))
    return U, S, Vᴴ
end

# Disambiguate Diagonal implementations
# -------------------------------------
# these shouldn't ever happen as blocktensors aren't diagonal
for f! in (
        :eig_full!, :eig_vals!, :eigh_full!, :eigh_vals!,
        :lq_compact!, :lq_full!, :qr_compact!, :qr_full!,
        :svd_full!, :svd_compact!, :svd_vals!,
    )
    @eval MAK.initialize_output(::typeof($f!), t::AbstractBlockTensorMap, ::DiagonalAlgorithm) =
        error("Blocktensors are incompatible with diagonal algorithm")
    @eval MAK.$f!(::AbstractBlockTensorMap, x, ::DiagonalAlgorithm) =
        error("Blocktensors are incompatible with diagonal algorithm")
end

_is_host_strided(::Type{<:Array}) = true
@static if isdefined(Base, :Memory)
    _is_host_strided(::Type{<:Base.Memory}) = true
end
_is_host_strided(::Type{<:SubArray{<:Any, <:Any, P}}) where {P} = _is_host_strided(P)
_is_host_strided(::Type{<:Base.ReshapedArray{<:Any, <:Any, P}}) where {P} = _is_host_strided(P)
_is_host_strided(::Type{<:LinearAlgebra.Adjoint{<:Any, P}}) where {P} = _is_host_strided(P)
_is_host_strided(::Type{<:LinearAlgebra.Transpose{<:Any, P}}) where {P} = _is_host_strided(P)
_is_host_strided(::Type{<:Strided.StridedView{<:Any, <:Any, P}}) where {P} = _is_host_strided(P)
_is_host_strided(::Type) = false

_is_host_blockmatrix(::Type{<:BlockMatrix{<:Any, R}}) where {R} =
    _is_host_strided(R) && _is_host_strided(eltype(R))
_is_host_blockmatrix(::Type) = false

function _blocks_mightalias(a::BlockMatrix, b::BlockMatrix)
    a === b && return true
    for x in BlockArrays.blocks(a), y in BlockArrays.blocks(b)
        Base.mightalias(x, y) && return true
    end
    return false
end

function TensorKit.Factorizations.truncate_domain!(tdst::AbstractBlockTensorMap, tsrc::AbstractBlockTensorMap, inds)
    TensorKit.foreachblock(tdst, tsrc) do c, (dst_block, src_block)
        I = get(inds, c, nothing)
        @assert !isnothing(I)
        if I isa AbstractVector{<:Integer} && eltype(I) !== Bool &&
                tdst !== tsrc && dst_block !== src_block &&
                _is_host_blockmatrix(typeof(dst_block)) &&
                _is_host_blockmatrix(typeof(src_block)) &&
                axes(dst_block, 1) == axes(src_block, 1) &&
                !_blocks_mightalias(dst_block, src_block)
            src_col_axes = axes(src_block, 2)
            for bi in blockaxes(dst_block, 1)
                for bj in blockaxes(dst_block, 2)
                    dst_sub = view(dst_block, bi, bj)
                    isempty(dst_sub) && continue
                    cols = view(I, axes(dst_block, 2)[bj])
                    dst_col = 1
                    for k in cols
                        sbj = findblockindex(src_col_axes, k)
                        src_sub = view(src_block, bi, BlockArrays.Block(Int(BlockArrays.block(sbj))))
                        sc = BlockArrays.blockindex(sbj)
                        @inbounds for r in axes(dst_sub, 1)
                            dst_sub[r, dst_col] = src_sub[r, sc]
                        end
                        dst_col += 1
                    end
                end
            end
        else
            dst_dense = similar_dense(dst_block)
            src_dense = copy_dense!(similar_dense(src_block), src_block)
            @views dst_dense .= src_dense[:, I]
            # deal with the case where the output is not in-place
            dst_dense === dst_block || copy_blocks!(dst_block, dst_dense)
        end
        return nothing
    end
    return tdst
end
function TensorKit.Factorizations.truncate_codomain!(tdst::AbstractBlockTensorMap, tsrc::AbstractBlockTensorMap, inds)
    TensorKit.foreachblock(tdst, tsrc) do c, (dst_block, src_block)
        I = get(inds, c, nothing)
        @assert !isnothing(I)
        if I isa AbstractVector{<:Integer} && eltype(I) !== Bool &&
                tdst !== tsrc && dst_block !== src_block &&
                _is_host_blockmatrix(typeof(dst_block)) &&
                _is_host_blockmatrix(typeof(src_block)) &&
                axes(dst_block, 2) == axes(src_block, 2) &&
                !_blocks_mightalias(dst_block, src_block)
            src_row_axes = axes(src_block, 1)
            for bj in blockaxes(dst_block, 2)
                for bi in blockaxes(dst_block, 1)
                    dst_sub = view(dst_block, bi, bj)
                    isempty(dst_sub) && continue
                    rows = view(I, axes(dst_block, 1)[bi])
                    dst_row = 1
                    for k in rows
                        sbi = findblockindex(src_row_axes, k)
                        src_sub = view(src_block, BlockArrays.Block(Int(BlockArrays.block(sbi))), bj)
                        sr = BlockArrays.blockindex(sbi)
                        @inbounds for col in axes(dst_sub, 2)
                            dst_sub[dst_row, col] = src_sub[sr, col]
                        end
                        dst_row += 1
                    end
                end
            end
        else
            dst_dense = similar_dense(dst_block)
            src_dense = copy_dense!(similar_dense(src_block), src_block)
            @views dst_dense .= src_dense[I, :]
            # deal with the case where the output is not in-place
            dst_dense === dst_block || copy_blocks!(dst_block, dst_dense)
        end
        return nothing
    end
    return tdst
end
