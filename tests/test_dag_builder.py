# String annotations on purpose: checks that aliases resolve via get_type_hints.
from __future__ import annotations

import typing
from collections.abc import Callable

import jax
import jax.numpy as jnp
import pytest
from jax import Array
from jaxtyping import Float

from klax.dag import (
    Block,
    GraphBuilder,
    GraphFunctionDef,
    GraphModel,
    Variable,
    block,
)

PhysicalX = Variable[Array, "x", "physical"]
LatentX = Variable[Array, "x", "latent"]
Energy = Variable[Array, "e"]
Force = Variable[Array, "f"]
ScaledX = Variable[Array, "x", "scaled"]
Total = Variable[Array, "total"]
Scale = Variable[Array, "s"]
FloatPhysicalX = Variable[
    float, "x", "physical"
]  # same name and space as PhysicalX
# Same variable, declared twice. Module level, because ruff's UP037 autofix
# would unquote the strings of an inline `Variable[...]` in a signature here.
VectorA = Variable[Float[Array, "n"], "v"]
VectorB = Variable[Float[Array, "n"], "v"]
type AliasedX = Variable[Array, "x", "aliased"]


def test_annotated_block_signature():
    @block
    def encode(params, x: PhysicalX) -> LatentX:
        return x / 2

    assert encode.name == "encode"
    assert encode.inputs == (PhysicalX,)
    assert encode.outputs == (LatentX,)
    assert encode.uses == ()
    assert encode.fn({}, (), (4.0,)) == (2.0,)


def test_variable_identity_is_name_and_space():
    assert PhysicalX != LatentX
    assert PhysicalX == Variable[Array, "x", "physical"]  # equal by value
    assert hash(PhysicalX) == hash(Variable[Array, "x", "physical"])
    assert PhysicalX == FloatPhysicalX  # type is not part of the identity
    # Orderable by (name, space); a runtime-only property of the keys.
    assert Energy < LatentX < PhysicalX  # ty: ignore[unsupported-operator]
    assert repr(PhysicalX) == "Variable[Array, 'x', 'physical']"
    assert repr(Energy) == "Variable[Array, 'e']"


def test_multi_key_dicts_cross_jit_and_vmap():
    """JAX sorts dict keys when flattening, so keys must be orderable."""
    g = GraphBuilder()

    @g.block
    def encode(params, x: PhysicalX) -> LatentX:
        return 2 * x

    @g.block
    def energy(params, x: LatentX, s: Scale) -> Energy:
        return s * jnp.sum(x**2)

    model = GraphModel(None, g.build())
    xs = jnp.arange(6.0).reshape(3, 2)
    out = jax.jit(
        jax.vmap(
            lambda have: model.run(have, (Energy, LatentX, PhysicalX)),
        )
    )({PhysicalX: xs, Scale: jnp.ones(3)})
    assert set(out) == {Energy, LatentX, PhysicalX}
    assert jnp.allclose(out[LatentX], 2 * xs)


def test_uses_multiple_outputs_and_argument_order():
    g = GraphBuilder()

    @g.block
    def encode(params, x: PhysicalX) -> LatentX:
        return params * x

    @g.block
    def energy(params, x: LatentX) -> Energy:
        return jnp.sum(x**2)

    # Sub-graph function placed after the input and as keyword-only argument.
    @g.block(name="force")
    def force_block(
        params, x: LatentX, *, en: Callable[[LatentX], Energy]
    ) -> Force:
        return -jax.grad(en)(x)

    @g.block
    def both(params, x: LatentX, s: Scale) -> tuple[ScaledX, Total]:
        return s * x, jnp.sum(x)

    graph = g.build()
    assert [b.name for b in graph.blocks] == [
        "encode",
        "energy",
        "force",
        "both",
    ]
    assert graph.blocks[2].uses == (GraphFunctionDef((LatentX,), (Energy,)),)

    model = GraphModel(params=jnp.array(2.0), graph=graph)
    x = jnp.array([1.0, 2.0])
    out = jax.jit(lambda m, x: m.run({PhysicalX: x}, (Force,)))(model, x)
    assert jnp.allclose(out[Force], -2 * (2.0 * x))

    out = model.run({LatentX: x, Scale: 3.0}, (ScaledX, Total, Energy))
    assert jnp.allclose(out[ScaledX], 3.0 * x)
    assert jnp.allclose(out[Total], jnp.sum(x))
    assert jnp.allclose(out[Energy], jnp.sum(x**2))  # from supplied LatentX

    fn = model.function(GraphFunctionDef((PhysicalX,), (Energy,)))
    assert jnp.allclose(fn(x), jnp.sum((2.0 * x) ** 2))


def test_builder_returns_function_unchanged():
    g = GraphBuilder()

    def encode(params, x: PhysicalX) -> LatentX:
        return x

    assert g.block(encode) is encode
    assert [b.name for b in g.build().blocks] == ["encode"]

    g = GraphBuilder()
    assert g.block(name="encode2")(encode) is encode
    assert [b.name for b in g.build().blocks] == ["encode2"]


def test_type_is_informational():
    """Re-created jaxtyping types are not equal, which must not matter."""
    assert VectorA == VectorB
    assert VectorA.type != VectorB.type  # re-created jaxtyping types
    g = GraphBuilder()

    @g.block
    def a(params, v: VectorA) -> Energy:
        return jnp.sum(v)

    @g.block
    def b(params, v: VectorB) -> Force:
        return v

    graph = g.build()
    assert graph.blocks[0].inputs == graph.blocks[1].inputs


def test_add_block_requires_variable_keys():
    g = GraphBuilder()
    with pytest.raises(TypeError, match="requires variables"):
        g.add_block(Block("s", ("a",), ("b",), lambda p, s, a: a, ()))  # ty: ignore[invalid-argument-type]


def _first_is_variable(x: PhysicalX) -> LatentX:
    raise NotImplementedError


def _missing_annotation(params, x) -> LatentX:
    raise NotImplementedError


def _missing_return(params, x: PhysicalX):
    raise NotImplementedError


def _plain_type(params, x: Array) -> LatentX:
    raise NotImplementedError


def _ellipsis_callable(params, f: Callable[..., Energy]) -> LatentX:
    raise NotImplementedError


def _variadic_return(params, x: PhysicalX) -> tuple[LatentX, ...]:
    raise NotImplementedError


def _varargs(params, *xs: PhysicalX) -> LatentX:
    raise NotImplementedError


def _positional_only(params, x: PhysicalX, /) -> LatentX:
    raise NotImplementedError


def _bare_callable(params, f: typing.Callable) -> LatentX:
    raise NotImplementedError


def _type_alias(params, x: AliasedX) -> LatentX:
    raise NotImplementedError


@pytest.mark.parametrize(
    "fn, match",
    [
        (lambda: None, "first parameter"),
        (_first_is_variable, "first parameter"),
        (_missing_annotation, "no annotation"),
        (_missing_return, "missing return"),
        (_plain_type, "not a graph variable"),
        (_ellipsis_callable, "listed explicitly"),
        (_variadic_return, "variable-length"),
        (_varargs, r"\*args"),
        (_type_alias, "not a graph variable"),
        (_bare_callable, "Callable\\[\\[inputs"),
        (_positional_only, "positional-only"),
    ],
)
def test_annotation_errors(fn, match):
    with pytest.raises(TypeError, match=match):
        block(fn)


def test_variable_construction_errors():
    with pytest.raises(TypeError, match="expected Variable"):
        Variable[Array]  # ty: ignore[invalid-type-form]
    with pytest.raises(TypeError, match="already a Variable"):
        Variable[PhysicalX, "y"]
    with pytest.raises(TypeError, match="name must be"):
        Variable[Array, 1]
    with pytest.raises(TypeError, match="space must be"):
        Variable[Array, "x", ""]
    with pytest.raises(TypeError, match="cannot be instantiated"):
        Variable()  # ty: ignore[call-non-callable]
