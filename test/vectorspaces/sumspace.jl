using Test, TestExtras
using TensorKit, BlockTensorKit

@testset "CartesianSpace" begin
    using TensorKit, BlockTensorKit
    using Test, TestExtras

    using TensorKit: hassector

    ds = [2, 3, 2]
    d = sum(ds)

    V = SumSpace(Ref(ℝ) .^ ds)
    # TODO: cannot implement this because of how TensorKit does ⊕
    # @test eval(Meta.parse(sprint(show, V))) == V
    # @test eval(Meta.parse(sprint(show, typeof(V)))) == typeof(V)
    @test isa(V, VectorSpace)
    @test isa(V, ElementarySpace)

    @test isa(InnerProductStyle(V), HasInnerProduct)
    @test isa(InnerProductStyle(V), EuclideanInnerProduct)
    @test isa(V, SumSpace)

    @test !isdual(V)
    @test !isdual(V')

    @test @constinferred(hash(V)) == hash(deepcopy(V))
    @test V ==
        @constinferred(dual(V)) ==
        @constinferred(conj(V)) ==
        @constinferred(adjoint(V))
    @test field(V) == ℝ

    @test @constinferred(sectortype(V)) == Trivial
    @test ((@constinferred sectors(V))...,) == (Trivial(),)
    @test length(sectors(V)) == 1
    @test @constinferred(hassector(V, Trivial()))
    @test @constinferred(dim(V)) == d == @constinferred(dim(V, Trivial()))
    @test dim(@constinferred(typeof(V)())) == 0
    @test (sectors(typeof(V)())...,) == ()
    @test @constinferred(axes(V)) == Base.OneTo(d)
    W = @constinferred SumSpace(ℝ^1)
    @test @constinferred(unitspace(V)) == W == unitspace(typeof(V))
    @test @constinferred(⊞(V, V)) == SumSpace(vcat(V.spaces, V.spaces))
    @test @constinferred(⊞(V, unitspace(V))) == SumSpace(vcat(V.spaces, ℝ^1))
    @test @constinferred(⊞(V, V, V, V)) == SumSpace(repeat(V.spaces, 4))
    @test @constinferred(fuse(V, V)) ≅ SumSpace(ℝ^(d^2))
    @test @constinferred(fuse(V, V', V, V')) ≅ SumSpace(ℝ^(d^4))
    @test @constinferred(flip(V)) ≅ V'
    @test flip(V) ≅ V
    @test flip(V) ≾ V
    @test flip(V) ≿ V
    @test V ≺ ⊞(V, V)
    @test !(V ≻ ⊞(V, V))
end

@testset "ComplexSpace" begin
    using TensorKit, BlockTensorKit
    using Test, TestExtras

    using TensorKit: hassector

    ds = [2, 3, 2]
    d = sum(ds)
    V = SumSpace(ComplexSpace.(ds))

    @test isa(V, VectorSpace)
    @test isa(V, ElementarySpace)

    @test isa(InnerProductStyle(V), HasInnerProduct)
    @test isa(InnerProductStyle(V), EuclideanInnerProduct)
    @test isa(V, SumSpace)

    @test !isdual(V)
    @test isdual(V')

    @test @constinferred(hash(V)) == hash(deepcopy(V))
    @test @constinferred(dual(V)) == @constinferred(conj(V)) == @constinferred(adjoint(V))
    @test field(V) == ℂ

    @test @constinferred(sectortype(V)) == Trivial
    @test ((@constinferred sectors(V))...,) == (Trivial(),)
    @test length(sectors(V)) == 1
    @test @constinferred(hassector(V, Trivial()))
    @test @constinferred(dim(V)) == d == @constinferred(dim(V, Trivial()))
    @test dim(@constinferred(typeof(V)())) == 0
    @test (sectors(typeof(V)())...,) == ()
    @test @constinferred(axes(V)) == Base.OneTo(d)
    W = @constinferred SumSpace(ℂ^1)
    @test @constinferred(unitspace(V)) == W == unitspace(typeof(V))
    @test @constinferred(⊞(V, V)) == SumSpace(vcat(V.spaces, V.spaces))
    @test @constinferred(⊞(V, unitspace(V))) == SumSpace(vcat(V.spaces, ℂ^1))
    @test @constinferred(⊞(V, V, V, V)) == SumSpace(repeat(V.spaces, 4))
    @test @constinferred(fuse(V, V)) ≅ SumSpace(ℂ^(d^2))
    @test @constinferred(fuse(V, V', V, V')) ≅ SumSpace(ℂ^(d^4))
    @test @constinferred(flip(V)) ≅ V'
    @test flip(V) ≅ V
    @test flip(V) ≾ V
    @test flip(V) ≿ V
    @test V ≺ ⊞(V, V)
    @test !(V ≻ ⊞(V, V))
end

@testset "GradedSpace" begin
    using TensorKit, BlockTensorKit
    using Test, TestExtras

    using TensorKit: hassector

    V1 = U1Space(0 => 1, 1 => 1)
    V2 = U1Space(0 => 1, 1 => 2)
    V3 = U1Space(0 => 1, 1 => 1)
    d = dim(V1) + dim(V2) + dim(V3)
    V = SumSpace(V1, V2, V3)

    @test isa(V, VectorSpace)
    @test isa(V, ElementarySpace)

    @test isa(InnerProductStyle(V), HasInnerProduct)
    @test isa(InnerProductStyle(V), EuclideanInnerProduct)
    @test isa(V, SumSpace)

    @test !isdual(V)
    @test isdual(V')

    @test @constinferred(hash(V)) == hash(deepcopy(V))
    @test @constinferred(dual(V)) == @constinferred(conj(V)) == @constinferred(adjoint(V))
    @test field(V) == ℂ

    @test @constinferred(sectortype(V)) == sectortype(V1)
    @test ((@constinferred sectors(V))...,) == (U1Irrep(0), U1Irrep(1))
    @test issorted(sectors(V))
    @test length(sectors(V)) == 2
    @test @constinferred(hassector(V, U1Irrep(0)))
    @test !@constinferred(hassector(V, U1Irrep(2)))
    @test @constinferred(dim(V)) ==
        d ==
        @constinferred(dim(V, U1Irrep(0))) + @constinferred(dim(V, U1Irrep(1)))
    @test dim(@constinferred(typeof(V)())) == 0
    @test (sectors(typeof(V)())...,) == ()
    @test @constinferred(axes(V)) == Base.OneTo(d)
    W = @constinferred SumSpace(U1Space(0 => 1))
    @test @constinferred(unitspace(V)) == W == @constinferred(unitspace(typeof(V)))
    @test @constinferred(⊞(V, V)) == SumSpace(vcat(V.spaces, V.spaces))
    @test @constinferred(⊞(V, unitspace(V))) == SumSpace(vcat(V.spaces, unitspace(V1)))
    @test @constinferred(⊞(V, V, V, V)) == SumSpace(repeat(V.spaces, 4))
    @test @constinferred(fuse(V, V)) ≅ SumSpace(U1Space(0 => 9, 1 => 24, 2 => 16))
    @test @constinferred(fuse(V, V', V, V')) ≅
        SumSpace(U1Space(0 => 913, 1 => 600, -1 => 600, 2 => 144, -2 => 144))
    @test @constinferred(flip(V)) ≅ SumSpace(flip.(V.spaces)...)
    @test flip(V) ≅ V
    @test flip(V) ≾ V
    @test flip(V) ≿ V
    @test V ≺ ⊞(V, V)
    @test !(V ≻ ⊞(V, V))
end

@testset "Multifusion" begin
    using TensorKit, BlockTensorKit
    using Test, TestExtras

    using TensorKit: hassector

    I = IsingBimodule

    C0, C1, D0, D1, M, Mop = I(1, 1, 0), I(1, 1, 1), I(2, 2, 0), I(2, 2, 1), I(1, 2, 0), I(2, 1, 0)

    V1 = Vect[I](C0 => 1, C1 => 1)
    V2 = Vect[I](D0 => 1, D1 => 1)
    V3 = Vect[I](M => 1) # no Mop
    d = dim(V1) + dim(V2) + dim(V3)
    V = SumSpace(V1, V2, V3)

    @test isa(V, VectorSpace)
    @test isa(V, ElementarySpace)

    @test isa(InnerProductStyle(V), HasInnerProduct)
    @test isa(InnerProductStyle(V), EuclideanInnerProduct)
    @test isa(V, SumSpace)

    @test !isdual(V)
    @test isdual(V')

    @test @constinferred(hash(V)) == hash(deepcopy(V))
    @test @constinferred(dual(V)) == @constinferred(conj(V)) == @constinferred(adjoint(V))
    @test field(V) == ℂ

    @test_throws ArgumentError unitspace(V1)
    @test_throws ArgumentError unitspace(V)
    @test_throws ArgumentError unitspace(SumSpace(V1))

    @test @constinferred(sectortype(V)) == sectortype(V1)
    @test ((@constinferred sectors(V))...,) == (C0, C1, M, D0, D1) # sorted order
    @test issorted(sectors(V))
    @test length(sectors(V)) == 5
    @test @constinferred(hassector(V, M))
    @test !@constinferred(hassector(V, Mop))
    @test @constinferred(dim(V)) ==
        d ==
        @constinferred(sum(dim(s) for s in sectors(V)))
    @test dim(@constinferred(typeof(V)())) == 0
    @test (sectors(typeof(V)())...,) == ()

    # (left/right)unitspace tests
    WC = @constinferred SumSpace(Vect[I](C0 => 1))
    WD = @constinferred SumSpace(Vect[I](D0 => 1))
    WM = @constinferred SumSpace(V3)
    WMop = @constinferred SumSpace(Vect[I](Mop => 1))
    for W in [WC, WD]
        @test isunitspace(W)
        @test W == @constinferred(leftunitspace(W)) == @constinferred(rightunitspace(W))
        @test_throws ArgumentError unitspace(typeof(W))
    end

    # a `SumSpace` is only well-defined as a single left/right unit when ALL of its
    # components, taken together, are homogeneously colored -- exactly like a plain
    # `GradedSpace`. Combinations that mix components with different left and/or right
    # units are rejected, even if they happen to agree on one side.
    @test_throws SpaceMismatch leftunitspace(V)
    @test_throws SpaceMismatch rightunitspace(V)
    @test_throws SpaceMismatch leftunitspace(SumSpace(V1, V3))
    @test_throws SpaceMismatch rightunitspace(SumSpace(V2, V3))
    @test leftunitspace(WMop) == WD && rightunitspace(WMop) == WC
    @test leftunitspace(WM) == WC && rightunitspace(WM) == WD
    @test_throws ArgumentError unitspace(WM)
    @test_throws ArgumentError unitspace(WMop)

    Wempty = SumSpace(Vect[I]())
    Wzero = zerospace(V)
    @test_throws ArgumentError unitspace(Wempty)
    @test_throws ArgumentError unitspace(Wzero)
    for f in (leftunitspace, rightunitspace)
        @test_throws ArgumentError f(Wempty)
    end

    VC = SumSpace(V1, V1)
    VCM = SumSpace(V1, V3)
    VMD = SumSpace(V2, V3)

    @test @constinferred(⊞(V, V)) == SumSpace(vcat(V.spaces, V.spaces))
    @test_throws ArgumentError unitspace(VCM)
    @test_throws SpaceMismatch leftunitspace(VCM)
    @test_throws SpaceMismatch rightunitspace(VMD)

    @test @constinferred(⊞(V, V, V, V)) == SumSpace(repeat(V.spaces, 4))
    @test @constinferred(fuse(VC, VC)) ≅ SumSpace(Vect[I](C0 => 8, C1 => 8))
    @test @constinferred(fuse(VC, VC', VC, VC')) ≅
        SumSpace(Vect[I](C0 => 128, C1 => 128))
    @test @constinferred(flip(V)) ≅ SumSpace(flip.(V.spaces)...)
    @test flip(V) ≅ V
    @test flip(V) ≾ V
    @test flip(V) ≿ V
    @test V ≺ ⊞(V, V)
    @test !(V ≻ ⊞(V, V))

    # blocksectors tests
    @test issetequal(@constinferred(blocksectors(one(V) ← one(V))), (C0, D0))
    @test_throws SpaceMismatch V ← V # `V` itself is not homogeneously colored
    @test @constinferred(blocksectors(one(V))) == [C0, D0]
    @test issetequal(@constinferred(blocksectors(VC^2)), blocksectors(VC ← VC))
    for v in [VCM, VMD]
        @test_throws SpaceMismatch v^2 # not homogeneously colored
    end
    for v in [WM, WMop]
        @test_throws SpaceMismatch v^2
        @test issetequal(@constinferred(blocksectors(v ← v)), blocksectors(v))
    end
end

@testset "sectorhash and sectorequal" begin
    V = Vect[U1Irrep](0 => 2, 1 => 2, -1 => 2) ⊞ Vect[U1Irrep](0 => 3, 1 => 1) ⊞ Vect[U1Irrep](2 => 1)
    V′ = Vect[U1Irrep](0 => 1, 1 => 1, -1 => 3) ⊞ Vect[U1Irrep](0 => 1, 1 => 2) ⊞ Vect[U1Irrep](2 => 4)
    @test TensorKit.sectorequal(V, V′)
    @test TensorKit.sectorhash(V, UInt(1)) == TensorKit.sectorhash(V′, UInt(1))
    @test !TensorKit.sectorequal(V, V')
    for V″ in (V ⊞ V, V[[3, 1, 2]], ⊞(⊕(V)), ⊞(Vect[U1Irrep](0 => 1, 1 => 1, -1 => 1, 2 => 1)))
        @test TensorKit.sectorequal(V, V″)
        @test TensorKit.sectorhash(V, UInt(1)) == TensorKit.sectorhash(V″, UInt(1))
    end
    @test !TensorKit.sectorequal(V, V[1:2])

    fallback_equal(a, b) = invoke(TensorKit.sectorequal, Tuple{ElementarySpace, ElementarySpace}, a, b)
    randcomp() = Vect[U1Irrep](c => rand(0:1) for c in -2:2)
    for _ in 1:500
        dual = rand(Bool)
        a, b = (SumSpace([randcomp() for _ in 1:rand(1:4)]) for _ in 1:2)
        a, b = dual ? (a', b') : (a, b)
        @test TensorKit.sectorequal(a, b) == fallback_equal(a, b)
        TensorKit.sectorequal(a, b) &&
            @test TensorKit.sectorhash(a, UInt(1)) == TensorKit.sectorhash(b, UInt(1))
    end
    @test axes(V, U1Irrep(1)) == [3, 4, 10]
    for W in (V ⊗ V ← V, V ⊗ V' ← V ⊗ V, (V ⊞ V) ⊗ V' ← V)
        @test blocksectors(W) == blocksectors(convert(TensorMapSpace, W))
    end
    @test blocksectors(V′ ⊗ V′' ← V′) == blocksectors(V ⊗ V' ← V)
end

@testset "Allocation-free SumSpace dim and TensorMapSumSpace/BlockTensorMap dim" begin
    _dim_allocs(x) = (dim(x); @allocated dim(x))
    Vs = SumSpace(ℂ^2, ℂ^3, ℂ^1)
    @test (@constinferred dim(Vs)) == 6
    @test _dim_allocs(Vs) == 0
    Vu = SumSpace(Vect[U1Irrep](0 => 2, 1 => 1), Vect[U1Irrep](-1 => 1))
    @test (@constinferred dim(Vu)) == 4
    @test _dim_allocs(Vu) == 0
    Ve = SumSpace{ComplexSpace}()
    @test (@constinferred dim(Ve)) == 0
    @test _dim_allocs(Ve) == 0
    Wtr = Vs ⊗ Vs ← Vs
    @test (@constinferred dim(Wtr)) == dim(convert(TensorMapSpace, Wtr))
    @test _dim_allocs(Wtr) == 0
    t_undef = BlockTensorMap{TensorMap{Float64, ComplexSpace, 2, 1, Vector{Float64}}}(undef_blocks, Wtr)
    @test (@constinferred dim(t_undef)) == dim(Wtr)
    @test _dim_allocs(t_undef) == 0
    Wu = Vu ⊗ Vu' ← Vu
    @test dim(Wu) == dim(convert(TensorMapSpace, Wu))
    @test dim(zeros(Float64, Wu)) == dim(Wu)
end
