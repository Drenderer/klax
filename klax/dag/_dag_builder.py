"""Build [`Graph`s][klax.dag.Graph] from type-annotated functions.

Graph variables are declared with [`Variable`][klax.dag.Variable]:

```python
PhysicalX = Variable[Array, "x", "physical"]
LatentX = Variable[Array, "x", "latent"]
```

These objects serve both as type annotations of the blocks and as variable
keys of the graph, so a model built from these blocks is called as
`model.run({PhysicalX: x}, (LatentX,))`.
"""

import collections.abc
import inspect
import re
from collections.abc import Callable
from dataclasses import dataclass, field
from typing import (
    TYPE_CHECKING,
    Any,
    get_args,
    get_origin,
    get_type_hints,
    overload,
)

from ._dag import Block, Graph, GraphFunctionDef


def _type_name(t: Any) -> str:
    """Short display name of a type, e.g. `Array` or `Float[Array, 'n']`."""
    if isinstance(t, type):
        return t.__name__  # Also covers jaxtyping, e.g. "Float[Array, 'n']".
    # E.g. "jax.Array | None" -> "Array | None".
    return re.sub(r"\b(?:\w+\.)+(\w)", r"\1", repr(t))


@dataclass(frozen=True)
class VariableKey:
    """Graph key of a variable, created by [`Variable`][klax.dag.Variable].

    `Variable[T, name, space]` returns a `VariableKey(name, space, T)`; it is
    not meant to be instantiated directly. The key is used both as the type
    annotation in blocks and as the dictionary key in `have`, `want` and the
    results of [`GraphModel.run`][klax.dag.GraphModel.run].

    Identity (equality and hashing) is given by name and space only. The type
    is informational. Keys are ordered by name and space, because JAX sorts
    dictionary keys when a dictionary crosses `jax.jit` or `jax.vmap`.

    Attributes:
        name: Name of the variable.
        space: Optional tag distinguishing variables of the same name.
        type: Type of the variable's values.

    """

    name: str
    space: str | None
    type: Any = field(compare=False)

    def __lt__(self, other: "VariableKey") -> bool:
        if not isinstance(other, VariableKey):
            return NotImplemented
        return (self.name, self.space or "") < (other.name, other.space or "")

    def __str__(self) -> str:
        return self.name

    def __repr__(self) -> str:
        fields = [_type_name(self.type), repr(self.name)]
        if self.space is not None:
            fields.append(repr(self.space))
        return f"Variable[{', '.join(fields)}]"


if TYPE_CHECKING:
    # Static type checkers see `Variable[T, ...]` as `Annotated[T, ...]`, i.e.
    # as plain `T`. This has to be an import alias: `Variable = Annotated` does
    # not work, because `Annotated` is a special form and cannot be assigned.
    # (Same trick as `jaxtyping.Float`.)
    from typing import Annotated as Variable
else:

    class Variable:
        """Type annotation that declares a graph variable.

        `Variable[T, name]` or `Variable[T, name, space]` declares a graph
        variable with values of type `T`. Static type checkers treat it as
        plain `T`. At runtime, it creates the key under which the variable is
        stored in the graph.

        The subscript fields are:

        - `T`: Type of the variable's values.
        - `name`: Name of the variable, used for display.
        - `space` (optional): Tag distinguishing variables of the same name,
          e.g. `"physical"`, `"normalized"` or `"latent"`.

        Two declarations refer to the same graph variable if their name and
        space are equal. Hence, `x` in the physical and in the latent space are
        distinct, although they share the same name:

        !!! Example
            ```python
            PhysicalX = Variable[Array, "x", "physical"]
            LatentX = Variable[Array, "x", "latent"]
            ```

        """

        def __new__(cls, *args, **kwargs):
            raise TypeError(
                "Variable is a type annotation and cannot be instantiated"
            )

        def __class_getitem__(cls, item):
            if not isinstance(item, tuple) or not 2 <= len(item) <= 3:
                raise TypeError(
                    "expected Variable[type, name] or "
                    f"Variable[type, name, space], got Variable[{item!r}]"
                )
            typ, name, *rest = item
            space = rest[0] if rest else None
            if isinstance(typ, VariableKey):
                raise TypeError(f"{typ!r} is already a Variable")
            if not (isinstance(name, str) and name):
                raise TypeError(f"name must be a non-empty str, got {name!r}")
            if not (space is None or (isinstance(space, str) and space)):
                raise TypeError(
                    f"space must be a non-empty str or None, got {space!r}"
                )
            return VariableKey(name, space, typ)


def _as_key(hint: Any) -> VariableKey:
    """Validate that `hint` is a `Variable[...]` and return it as the key."""
    if not isinstance(hint, VariableKey):
        raise TypeError(f"{hint!r} is not a graph variable, use Variable[...]")
    return hint


def _as_keys(hint: Any) -> tuple[VariableKey, ...]:
    """Return the keys of a single `Variable[...]` or a tuple of them."""
    if get_origin(hint) is tuple:
        args = get_args(hint)
        if Ellipsis in args:
            raise TypeError(
                f"variable-length tuple {hint!r} cannot define graph variables"
            )
        return tuple(_as_key(a) for a in args)
    return (_as_key(hint),)


def _is_callable_hint(hint: Any) -> bool:
    # `typing.Callable[...]` and `collections.abc.Callable[...]` share this origin.
    return get_origin(hint) is collections.abc.Callable


def _gfd_from_hint(hint: Any) -> GraphFunctionDef[VariableKey]:
    """Turn `Callable[[A, B], C]` into `GraphFunctionDef((A, B), (C,))`."""
    if not get_args(hint):
        raise TypeError("use Callable[[inputs...], outputs]")
    args, ret = get_args(hint)
    if args is Ellipsis:
        raise TypeError(
            f"{hint!r}: sub-graph inputs must be listed explicitly, "
            "not given as '...'"
        )
    return GraphFunctionDef(tuple(_as_key(a) for a in args), _as_keys(ret))


# Frozen dataclass to ensure equality and hashability of the block's callable.
@dataclass(frozen=True)
class _AnnotatedBlockCallable:
    """Adapts an annotated function to the calling convention of a [Block][klax.dag.Block].

    `params` is passed positionally, all sub-graph functions and input
    variables are passed as keyword arguments to the parameters they were
    annotated on.

    Attributes:
        fn: The annotated function.
        subfunction_names: Parameter names, in the order of the block's `uses`.
        input_names: Parameter names, in the order of the block's `inputs`.
        single_output: Whether to wrap the output in a 1-tuple.

    """

    fn: Callable
    subfunction_names: tuple[str, ...]
    input_names: tuple[str, ...]
    single_output: bool

    def __call__(self, params, subfunctions, args):
        out = self.fn(
            params,
            **dict(zip(self.subfunction_names, subfunctions, strict=True)),
            **dict(zip(self.input_names, args, strict=True)),
        )
        return (out,) if self.single_output else out


def _block_from_annotations(fn: Callable, name: str) -> Block[VariableKey]:
    where = f"block {name!r}"
    try:
        hints = get_type_hints(fn, include_extras=True)
    except NameError as e:
        raise TypeError(
            f"{where}: cannot resolve type annotations ({e}). Variable "
            "aliases must be importable from the function's module."
        ) from e

    parameters = list(inspect.signature(fn).parameters.values())
    if not parameters:
        raise TypeError(f"{where}: expected a first parameter for `params`")
    params_parameter, *rest = parameters
    params_hint = hints.get(params_parameter.name)
    if params_parameter.kind is inspect.Parameter.KEYWORD_ONLY or (
        isinstance(params_hint, VariableKey) or _is_callable_hint(params_hint)
    ):
        raise TypeError(
            f"{where}: the first parameter must receive `params`, but "
            f"{params_parameter.name!r} is annotated as a graph variable or "
            "sub-graph function"
        )

    inputs: list[VariableKey] = []
    input_names: list[str] = []
    uses: list[GraphFunctionDef[VariableKey]] = []
    subfunction_names: list[str] = []
    for p in rest:
        if p.kind in (
            inspect.Parameter.VAR_POSITIONAL,
            inspect.Parameter.VAR_KEYWORD,
        ):
            raise TypeError(f"{where}: *args and **kwargs are not supported")
        if p.kind is inspect.Parameter.POSITIONAL_ONLY:
            raise TypeError(
                f"{where}: parameter {p.name!r} is positional-only, but "
                "variables and sub-graph functions are passed by keyword"
            )
        if p.name not in hints:
            raise TypeError(f"{where}: parameter {p.name!r} has no annotation")
        hint = hints[p.name]
        try:
            if _is_callable_hint(hint):
                uses.append(_gfd_from_hint(hint))
                subfunction_names.append(p.name)
            else:
                inputs.append(_as_key(hint))
                input_names.append(p.name)
        except TypeError as e:
            raise TypeError(f"{where}, parameter {p.name!r}: {e}") from e

    if "return" not in hints:
        raise TypeError(f"{where}: missing return annotation")
    try:
        outputs = _as_keys(hints["return"])
    except TypeError as e:
        raise TypeError(f"{where}, return annotation: {e}") from e
    single_output = get_origin(hints["return"]) is not tuple

    return Block(
        name=name,
        inputs=tuple(inputs),
        outputs=outputs,
        fn=_AnnotatedBlockCallable(
            fn, tuple(subfunction_names), tuple(input_names), single_output
        ),
        uses=tuple(uses),
    )


@overload
def block(
    fn: Callable, /, *, name: str | None = None
) -> Block[VariableKey]: ...
@overload
def block(
    fn: None = None, /, *, name: str | None = None
) -> Callable[[Callable], Block[VariableKey]]: ...
def block(
    fn: Callable | None = None, /, *, name: str | None = None
) -> Block[VariableKey] | Callable[[Callable], Block[VariableKey]]:
    """Decorate a function to turn it into a [`Block`][klax.dag.Block].

    The block is defined by the function's type annotations: The first
    parameter receives the parameters. Every other parameter is either an
    input variable annotated with [`Variable`][klax.dag.Variable], or a sub-graph
    function annotated with `Callable[[Variable[...], ...], Variable[...]]`. The return
    annotation is a single `Variable[...]` or a `tuple` of them. Each value is
    passed to the parameter it annotates, so the order of the parameters
    after `params` is arbitrary.

    !!! Example
        ```python
        LatentX = Variable[Array, "x", "latent"]
        Energy = Variable[Array, "e"]
        Force = Variable[Array, "f"]


        @block
        def energy(params, x: LatentX) -> Energy:
            return params.potential(x)


        @block(name="force")
        def force_block(
            params, e: Callable[[LatentX], Energy], x: LatentX
        ) -> Force:
            return -jax.grad(e)(x)
        ```

    Can be used as `@block` or `@block(name=...)`.

    Args:
        fn: The function to decorate.
        name: Optional name for the block. Defaults to None, which uses the
            function's name.

    Returns:
        The block, or a decorator creating it if `fn` is not given.

    """

    def decorator(fn: Callable) -> Block[VariableKey]:
        return _block_from_annotations(
            fn, name or getattr(fn, "__name__", repr(fn))
        )

    return decorator if fn is None else decorator(fn)


class GraphBuilder:
    """Convenience class for building a [`Graph`][klax.dag.Graph] from [`Block`][klax.dag.Block]s."""

    def __init__(self):
        self._blocks: list[Block[VariableKey]] = []

    def add_block(self, block: Block[VariableKey]):
        """Add a [`Block`][klax.dag.Block] to the graph.

        Args:
            block: The block to add. Its variable keys must be declared with
                [`Variable`][klax.dag.Variable].

        """
        keys = [*block.inputs, *block.outputs]
        for d in block.uses:
            keys += [*d.inputs, *d.outputs]
        if not all(isinstance(k, VariableKey) for k in keys):
            raise TypeError(
                f"block {block.name!r}: GraphBuilder requires variables "
                "declared with Variable[...]"
            )
        self._blocks.append(block)

    def block(self, fn: Callable | None = None, /, *, name: str | None = None):
        """Create a [`Block`][klax.dag.Block] and add it to the graph.

        Intended to be used as decorator `@g.block` or `@g.block(name=...)`.
        The block is defined as in [`block`][klax.dag.block], and the
        decorated function is returned unchanged.

        !!! Example
            ```python
            g = GraphBuilder()


            @g.block
            def my_block(
                params, x: Variable[Array, "x"]
            ) -> Variable[Array, "y"]:
                return x + 1
            ```

        Args:
            fn: The function to decorate.
            name: Optional name for the block. Defaults to None, which uses
                the function's name.

        """

        def decorator(fn: Callable) -> Callable:
            self._blocks.append(block(fn, name=name))
            return fn

        return decorator if fn is None else decorator(fn)

    def build(self) -> Graph[Any]:
        """Build the graph.

        Returns:
            Graph consisting of the added blocks.

        """
        # Typed `Graph[Any]`, not `Graph[VariableKey]`: Static type checkers see
        # the keys `Variable[T, ...]` as `T`, so a `Graph[VariableKey]` would
        # reject them in `run`, `plan`, etc.
        return Graph(tuple(self._blocks))
