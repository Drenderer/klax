from collections.abc import Callable

import jax
from jax import Array
from jaxtyping import Float

from klax.dag import (
    Block,
    Graph,
    GraphBuilder,
    Variable,
    to_dot,
    to_mermaid,
)

PhysicalX = Variable[Array, "x", "physical"]
LatentX = Variable[Float[Array, "n"], "x", "latent"]
Energy = Variable[Array, "e"]
Force = Variable[Array | None, "f"]


def _variable_graph() -> Graph:
    g = GraphBuilder()

    @g.block
    def encode(params, x: PhysicalX) -> LatentX:
        return x

    @g.block
    def energy(params, x: LatentX) -> Energy:
        return (x**2).sum()

    @g.block
    def force(params, e: Callable[[LatentX], Energy], x: LatentX) -> Force:
        return -jax.grad(e)(x)

    return g.build()


def _string_graph() -> Graph:
    return Graph(
        (
            Block("inc", ("a",), ("b",), lambda p, s, a: (a[0] + 1,), ()),
            Block("dbl", ("b",), ("c",), lambda p, s, a: (2 * a[0],), ()),
        )
    )


def test_dot_variable_labels():
    dot = to_dot(_variable_graph())
    assert '<x (physical)<font color="gray">: Array</font>>' in dot
    assert "<x (latent)<font color=\"gray\">: Float[Array, 'n']</font>>" in dot
    assert '<e<font color="gray">: Array</font>>' in dot  # no space
    assert '<f<font color="gray">: Array | None</font>>' in dot
    assert "uses ƒ0: x (latent) → e" in dot
    # Variables are rounded boxes; free inputs are additionally filled.
    assert "ellipse" not in dot
    assert "v0 [shape=box, label=<x (physical)" in dot
    assert 'style="rounded,filled", fillcolor=lightgray' in dot
    assert "style=rounded" in dot


def test_mermaid_variable_labels():
    mermaid = to_mermaid(_variable_graph())
    assert "x (physical)<span style='color:gray'>: Array</span>" in mermaid
    assert "e<span style='color:gray'>: Array</span>" in mermaid
    assert "uses ƒ0: x (latent) → e" in mermaid


def test_string_keys_fall_back_to_str():
    dot = to_dot(_string_graph())
    mermaid = to_mermaid(_string_graph())
    for key in "abc":
        assert f"label=<{key}>" in dot
        assert f'(["{key}"])' in mermaid
    assert 'gray">:' not in dot and "color:gray'" not in mermaid


def test_have_want_marks_inactive_blocks():
    graph = _variable_graph()
    dot = to_dot(graph, have=(PhysicalX,), want=(Energy,))
    mermaid = to_mermaid(graph, have=(PhysicalX,), want=(Energy,))
    # Only "force" (b2) is not needed for the energy.
    assert '"b2" [shape=box' in dot and "fontcolor=gray" in dot
    assert "class b2 inactive" in mermaid

    dot = to_dot(_string_graph(), have=("a",), want=("b",))
    assert dot.count("style=dashed") > 0
