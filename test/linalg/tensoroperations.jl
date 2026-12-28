using Test, TestExtras
using BlockTensorKit
using TensorKit
using TensorOperations
using Random
using LinearAlgebra: norm, mul!

##
Vtr = (
    SumSpace(ℂ^2, ℂ^1),
    SumSpace(ℂ^1, ℂ^2, ℂ^1)',
    SumSpace(ℂ^2, ℂ^3),
    SumSpace(ℂ^2, ℂ^2, ℂ^2),
    SumSpace(ℂ^1, ℂ^2, ℂ^3)',
)
W = Vtr[1] ⊗ Vtr[2] ⊗ Vtr[3] ← Vtr[4] ⊗ Vtr[5]
@testset "tensorcopy" begin
    for T in (Float32, ComplexF32), Asparse in (false, true)
        A = Asparse ? randn(T, W) : sprand(T, W, 0.5)
        B = convert(TensorMap, A)
        @tensor C1[4, 5, 1, 3, 2] := A[1, 2, 3, 4, 5]
        @tensor C2[4, 5, 1, 3, 2] := B[1, 2, 3, 4, 5]
        @test convert(TensorMap, C1) ≈ C2
    end
end
##

@testset "tensoradd" begin
    for T in (Float32, ComplexF32), Asparse in (false, true), Bsparse in (false, true)
        A = !Asparse ? randn(T, W) : sprand(T, W, 0.5)
        B = !Bsparse ? randn(T, W) : sprand(T, W, 0.5)
        α = randn(T)
        @tensor C1[a, b, c, d, e] := A[a, b, c, d, e] + α * B[a, b, c, d, e]
        @tensor C2[a, b, c, d, e] :=
            convert(TensorMap, A)[a, b, c, d, e] + α * convert(TensorMap, B)[a, b, c, d, e]
        @test convert(TensorMap, C1) ≈ C2

        D = !Asparse ? randn(T, W) : sprand(T, W, 0.5)
        E = TensorOperations.tensoralloc_add(T, D, ((3, 2, 1, 5, 4), ()), true, Val(false))
        if Bsparse
            E = sparse(E)
        end
        E = Random.randn!(E)
        @tensor F1[a, b, c, d, e] := E[a, b, c, d, e] + α * conj(D[c, b, a, e, d])

        @tensor F2[a, b, c, d, e] :=
            convert(TensorMap, E)[a, b, c, d, e] +
            α * conj(convert(TensorMap, D)[c, b, a, e, d])
        @test convert(TensorMap, F1) ≈ F2
    end
end
##

# `TO.tensoradd!` is called directly here rather than through `@tensor`, so that the blockwise
# implementations stay covered independently of how TensorKit routes its index manipulations.
@testset "tensoradd! entry point" begin
    for T in (Float32, ComplexF32), Asparse in (false, true), p in (((3, 2, 1, 5, 4), ()), ((4, 5), (1, 3, 2))),
            conjA in (false, true)
        A = !Asparse ? randn(T, W) : sprand(T, W, 0.5)
        C = TensorOperations.tensoralloc_add(T, A, p, conjA, Val(false))
        Cref = TensorOperations.tensoralloc_add(T, convert(TensorMap, A), p, conjA, Val(false))
        TensorOperations.tensoradd!(
            C, A, p, conjA, one(T), zero(T),
            TensorOperations.DefaultBackend(), TensorOperations.DefaultAllocator()
        )
        TensorOperations.tensoradd!(
            Cref, convert(TensorMap, A), p, conjA, one(T), zero(T),
            TensorOperations.DefaultBackend(), TensorOperations.DefaultAllocator()
        )
        @test convert(TensorMap, C) ≈ Cref
        @test norm(C) ≈ norm(A)
    end
end
##

# The planar entry points are reached through `transpose!`, `trace_permute!` and `contract!`
# rather than through methods defined here, so they are pinned separately: a change in how
# TensorKit routes them would otherwise go unnoticed until it reached users.
@testset "planar entry points" begin
    for T in (Float32, ComplexF32), Asparse in (false, true)
        A = !Asparse ? randn(T, W) : sprand(T, W, 0.5)
        Ad = convert(TensorMap, A)
        # `(p₁..., reverse(p₂)...)` must be a cyclic rotation of (1, 2, 3, 5, 4) for this `W`
        for p in (((1, 2, 3), (4, 5)), ((1, 2), (4, 5, 3)), ((2, 3, 5), (1, 4)), ((3, 5, 4), (2, 1)))
            C = TensorOperations.tensoralloc_add(T, A, p, false, Val(false))
            Cd = TensorOperations.tensoralloc_add(T, Ad, p, false, Val(false))
            TensorKit.planaradd!(C, A, p, one(T), zero(T))
            TensorKit.planaradd!(Cd, Ad, p, one(T), zero(T))
            @test convert(TensorMap, C) ≈ Cd
            @test norm(C) ≈ norm(A)
        end

        # the planar order of a 2 <- 2 tensor is (1, 2, 4, 3), so legs 2 and 4 are the
        # cyclically adjacent pair that can be traced
        WB = W[1] ⊗ W[2] ← W[3] ⊗ W[2]
        B = !Asparse ? randn(T, WB) : sprand(T, WB, 0.7)
        @planar C1[a; b] := B[a c; b c]
        @planar C2[a; b] := convert(TensorMap, B)[a c; b c]
        @test convert(TensorMap, C1) ≈ C2

        WA, WB = W[1] ← W[3], W[3] ← W[2]'
        D = !Asparse ? randn(T, WA) : sprand(T, WA, 0.7)
        E = !Asparse ? randn(T, WB) : sprand(T, WB, 0.7)
        @planar F1[a; b] := D[a; c] * E[c; b]
        @planar F2[a; b] := convert(TensorMap, D)[a; c] * convert(TensorMap, E)[c; b]
        @test convert(TensorMap, F1) ≈ F2
    end
end

# for non-bosonic sectors `planartrace!` doesn't go through `trace_permute!`
@testset "planartrace! (fermionic, B sparse = $Bsparse, C sparse = $Csparse)" for Bsparse in (false, true),
        Csparse in (false, true)
    F = Vect[FermionParity]
    V1, V2, V3 = F(0 => 1, 1 => 1) ⊞ F(0 => 2), F(1 => 1) ⊞ F(0 => 1, 1 => 2), F(0 => 2, 1 => 1) ⊞ F(1 => 1)
    T = ComplexF64
    B = Bsparse ? sprand(T, V1 ⊗ V2 ← V3 ⊗ V2, 0.6) : randn(T, V1 ⊗ V2 ← V3 ⊗ V2)
    Bd = convert(TensorMap, B)
    @planar C1[a; b] := B[a c; b c]
    @planar C2[a; b] := Bd[a c; b c]
    @test convert(TensorMap, C1) ≈ C2
    for β in (zero(T), one(T), randn(T))
        α = randn(T)
        C = Csparse ? sprand(T, V1 ← V3, 0.5) : randn(T, V1 ← V3)
        Cd = TensorKit.planartrace!(convert(TensorMap, C), Bd, ((1,), (3,)), ((2,), (4,)), α, β)
        @test TensorKit.planartrace!(C, B, ((1,), (3,)), ((2,), (4,)), α, β) === C
        @test convert(TensorMap, C) ≈ Cd
    end
end

##

@testset "tensortrace" begin
    for T in (Float32, ComplexF32)
        A = randn(T, W[1] ⊗ W[2] ← W[2] ⊗ W[3])
        B = convert(TensorMap, A)
        @tensor C1[a, b] := A[a, c, c, b]
        @tensor C2[a, b] := B[a, c, c, b]
        @test convert(TensorMap, C1) ≈ C2

        A2 = randn(T, W[1] ⊗ W[2] ⊗ W[3] ← W[1] ⊗ W[2] ⊗ W[4] ⊗ W[3])
        B2 = convert(TensorMap, A2)
        @tensor D1[e, a, d] := A2[a, b, c, d, b, e, c]
        @tensor D2[e, a, d] := B2[a, b, c, d, b, e, c]
        @test convert(TensorMap, D1) ≈ D2
    end
end

##

@testset "tensorcontract" begin
    for T in (Float64, ComplexF64), Asparse in (false, true), Bsparse in (false, true)
        WA = W[1] ⊗ W[2] ⊗ W[3] ← W[1] ⊗ W[4]
        WB = W[3]' ⊗ W[5] ← W[2] ⊗ W[1]
        A = Asparse ? sprand(T, WA, 0.5) : rand(T, WA)
        B = Bsparse ? sprand(T, WB, 0.5) : rand(T, WB)
        @tensor C1[a, g, e, d, f] := A[a, b, c, d, e] * B[c, f, b, g]
        @tensor C2[a, g, e, d, f] :=
            convert(TensorMap, A)[a, b, c, d, e] * convert(TensorMap, B)[c, f, b, g]
        @test convert(TensorMap, C1) ≈ C2

        D = if Asparse
            sprand(real(T), W[1] ⊗ W[1] ← W[1], 0.5)
        else
            randn(real(T), W[1] ⊗ W[1] ← W[1])
        end
        E = Bsparse ? sprand(T, W[1] ⊗ W[1] ← W[1], 0.5) : randn(T, W[1] ⊗ W[1] ← W[1])
        @tensor F1[a, b, c, d, e, f] := D[a, b, c] * conj(E[d, e, f])
        @tensor F2[a, b, c, d, e, f] :=
            convert(TensorMap, D)[a, b, c] * conj(convert(TensorMap, E)[d, e, f])
        @test convert(TensorMap, F1) ≈ F2
    end
end

# testing `permute_twist!` in `blas_contract!` since contracted z is in A's codomain
# tested for a selfdual ℝ^d and fermionic space where permutes also twist
@testset "tensorcontract with permuted operands ($(spacetype(a)))" for (a, b, c) in (
        (SumSpace(ℝ^2, ℝ^1), SumSpace(ℝ^1, ℝ^2, ℝ^1), SumSpace(ℝ^2, ℝ^3)),
        (
            SumSpace(Vect[FermionParity](0 => 1, 1 => 1), Vect[FermionParity](0 => 2)),
            SumSpace(Vect[FermionParity](1 => 2), Vect[FermionParity](0 => 1, 1 => 1)),
            SumSpace(Vect[FermionParity](0 => 1), Vect[FermionParity](1 => 1)),
        ),
    )
    for Asparse in (false, true), Bsparse in (false, true)
        A = Asparse ? sprand(Float64, a ⊗ b ← c, 0.5) : randn(Float64, a ⊗ b ← c)
        B = Bsparse ? sprand(Float64, c ⊗ b' ← a, 0.5) : randn(Float64, c ⊗ b' ← a)
        @tensor C1[x; y] := A[x z; w] * B[w z; y]
        @tensor C2[x; y] := convert(TensorMap, A)[x z; w] * convert(TensorMap, B)[w z; y]
        @test convert(TensorMap, C1) ≈ C2
    end
end

##

# temporaries are `PtrArray`s, such that converting them into other storage is detected
struct TrackingAllocator
    live::Set{UInt} # temporaries that were handed out and not freed yet
    foreign::Base.RefValue{Int} # freed arrays that were not handed out as temporaries
end
TrackingAllocator() = TrackingAllocator(Set{UInt}(), Ref(0))
function TensorOperations.tensoralloc(
        ::Type{A}, structure, ::Val{istemp}, allocator::TrackingAllocator
    ) where {A <: AbstractArray, istemp}
    istemp || return TensorOperations.tensoralloc(A, structure, Val(false))
    x = fill!(
        TensorOperations.tensoralloc(A, structure, Val(true), TensorOperations.ManualAllocator()),
        NaN
    )
    push!(allocator.live, objectid(x))
    return x
end
function TensorOperations.tensorfree!(x::AbstractArray, allocator::TrackingAllocator)
    if objectid(x) in allocator.live
        delete!(allocator.live, objectid(x))
        TensorOperations.tensorfree!(x, TensorOperations.ManualAllocator())
    else
        allocator.foreign[] += 1
    end
    return nothing
end
function check_allocator(f)
    allocator = TrackingAllocator()
    @test f(allocator) ≈ f(TensorOperations.DefaultAllocator())
    @test allocator.foreign[] == 0
    return @test isempty(allocator.live)
end

@testset "allocator only frees what it allocated ($(sectortype(a)))" for (a, b, c) in (
        (SumSpace(ℂ^2, ℂ^1), SumSpace(ℂ^1, ℂ^2, ℂ^1), SumSpace(ℂ^2, ℂ^3)),
        (
            SumSpace(Vect[FermionParity](0 => 1, 1 => 1), Vect[FermionParity](0 => 2)),
            SumSpace(Vect[FermionParity](1 => 2), Vect[FermionParity](0 => 1, 1 => 1)),
            SumSpace(Vect[FermionParity](0 => 1), Vect[FermionParity](1 => 1)),
        ),
    )
    A = sprand(Float64, a ⊗ b ← c, 0.4)
    B = sprand(Float64, c ⊗ b' ← a, 0.4)
    D = sprand(Float64, a ← b, 0.4)
    E = sprand(Float64, a ← b, 0.4)
    X = sprand(Float64, a ⊗ b ← a ⊗ b, 0.5)

    check_allocator() do al
        return @tensor allocator = al R[x; q] := A[x z; w] * B[w z; y] * D[y; q]
    end
    check_allocator() do al # temporary receiving blocks outside of its initial pattern
        return @tensor allocator = al R[x; q] := A[x z; w] * B[w z; y] * (D[y; q] + 2 * E[y; q])
    end
    check_allocator() do al # several blocks of `X` are traced into the same output block
        return @tensor allocator = al R[x; q] := X[x z; y z] * D[y; q]
    end
    check_allocator() do al
        return @planar allocator = al R[x; q] := A[x z; w] * B[w z; y] * D[y; q]
    end
    Y = sprand(Float64, a ⊗ b ← a ⊗ b, 1.0)
    T = TensorOperations.tensoralloc(typeof(Y), a ⊗ b ← a ⊗ b, Val(true))
    @test_throws ArgumentError TensorKit.one!(T) # blocks of temporaries require an allocator
    @test_throws ArgumentError mul!(T, Y, Y')

    for f! in (TensorKit.one!, TensorKit.isomorphism!, TensorKit.isometry!)
        check_allocator() do al # blocks of a temporary off the diagonal are kept
            T = TensorOperations.tensoralloc_add(Float64, Y, ((1, 2), (3, 4)), false, Val(true), al)
            TensorOperations.tensoradd!(
                T, Y, ((1, 2), (3, 4)), false, 1, 0, TensorOperations.DefaultBackend(), al
            )
            n = norm(f!(T))
            TensorOperations.tensorfree!(T, al)
            return n
        end
    end

    # permuted and BLAS-compatible destinations, without and with blocks outside of the product
    @tensor C1[x y; p q] := A[x q; w] * B[w p; y]
    @tensor C2[x q; p y] := A[x q; w] * B[w p; y]
    for C in (spzeros(Float64, space(C1)), sprand(Float64, space(C1), 1.0))
        check_allocator() do al
            C′ = copy(C)
            return @tensor allocator = al C′[x y; p q] += A[x q; w] * B[w p; y]
        end
    end
    for C in (spzeros(Float64, space(C2)), sprand(Float64, space(C2), 1.0))
        check_allocator() do al
            C′ = copy(C)
            return @tensor allocator = al C′[x q; p y] += A[x q; w] * B[w p; y]
        end
    end
end

struct _FaultAllocErr <: Exception end
struct _FaultFreeErr <: Exception end
mutable struct _FaultAlloc
    allocs::Int; frees::Int; live::IdSet{Any}; fail_alloc::Int; fail_free::Int
end
function TensorOperations.tensoralloc(::Type{A}, s, ::Val{true}, al::_FaultAlloc) where {A <: AbstractArray}
    al.allocs + 1 == al.fail_alloc && throw(_FaultAllocErr())
    al.allocs += 1
    x = TensorOperations.tensoralloc(A, s, Val(true), TensorOperations.DefaultAllocator())
    push!(al.live, x); return x
end
TensorOperations.tensorfree!(x::AbstractArray, al::_FaultAlloc) =
    (delete!(al.live, x); (al.frees += 1) == al.fail_free && throw(_FaultFreeErr()); nothing)

@testset "Rollback on partial tensoralloc and iterative tensorfree!" begin
    W = SumSpace(ℂ^2, ℂ^1) ← SumSpace(ℂ^2, ℂ^1)
    BT, SBT, ks = typeof(zeros(Float64, W)), typeof(spzeros(Float64, W)), collect(CartesianIndices((2, 2)))
    for fn in (al -> TensorOperations.tensoralloc(BT, W, Val(true), al), al -> BlockTensorKit._tensoralloc(SBT, W, ks, Val(true), al))
        for k in 1:4
            al = _FaultAlloc(0, 0, IdSet{Any}(), k, 0)
            @test_throws _FaultAllocErr fn(al)
            @test isempty(al.live) && al.allocs == al.frees == k - 1
        end
        al_mask = _FaultAlloc(0, 0, IdSet{Any}(), 4, 1)
        @test_throws _FaultAllocErr fn(al_mask)
        @test isempty(al_mask.live) && al_mask.allocs == al_mask.frees == 3
        al = _FaultAlloc(0, 0, IdSet{Any}(), 0, 2)
        @test_throws _FaultFreeErr TensorOperations.tensorfree!(fn(al), al)
        @test isempty(al.live) && al.frees == 4
    end
    V2 = SumSpace(ℂ^2, ℂ^1)
    W2 = V2 ⊗ V2 ← V2 ⊗ V2
    A2, B2 = spzeros(Float64, W2), spzeros(Float64, W2)
    I4 = CartesianIndex(1, 1, 1, 1)
    A2[I4] = ones(ℂ^2 ⊗ ℂ^2 ← ℂ^2 ⊗ ℂ^2)
    B2[I4] = ones(ℂ^2 ⊗ ℂ^2 ← ℂ^2 ⊗ ℂ^2)
    pA, pB, pAB = ((2, 1), (3, 4)), ((1, 2), (3, 4)), ((1, 3), (2, 4))
    C2 = spzeros(Float64, TensorOperations.tensorcontract_structure(A2, pA, false, B2, pB, false, pAB))
    al_tc = _FaultAlloc(0, 0, IdSet{Any}(), 2, 0)
    @test_throws _FaultAllocErr TensorOperations.tensorcontract!(
        C2, A2, pA, false, B2, pB, false, pAB, 1.0, 0.0,
        TensorOperations.DefaultBackend(), al_tc,
    )
    @test isempty(al_tc.live) && al_tc.allocs == al_tc.frees >= 1
end
