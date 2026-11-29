"""Implements the core elements of a graph-based model building approach."""

from collections.abc import Callable, Hashable, Iterable
from dataclasses import dataclass
from functools import cached_property
from graphlib import CycleError, TopologicalSorter
from typing import Any

import equinox as eqx
from jaxtyping import PyTree


@dataclass(frozen=True)
class GraphFunctionDef[K: Hashable]:
    """Definition of a graph function in terms of inputs to outputs."""

    inputs: tuple[K, ...]
    outputs: tuple[K, ...]


class GraphFunction[K: Hashable](eqx.Module):
    """A section of a [graph][klax.dag.Graph] as a pure callable.

    !!!Note:
        The entire parameter container is bound to the function. If the
        function only uses a subset of the parameters this can sometimes lead to
        inefficiencies. For example, if the function is a vector field that is
        passed to `diffrax.diffeqsolve`, then `BacksolveAdjoint` will carry
        cotangents for the entire parameter container, even if only a subset of
        the parameters are actually used in the vector field.
    """

    params: PyTree
    graph: "Graph[K]" = eqx.field(static=True)
    definition: GraphFunctionDef[K] = eqx.field(static=True)

    def __call__(self, *args) -> Any:
        """Evaluate the graph function.

        Raises:
            TypeError: If an unexpected number of inputs arguments are passed.

        Returns:
            Any: The value of the output variable, or a tuple of output variable
                values, if the graph function has multiple outputs.

        """
        if len(args) != len(self.definition.inputs):
            raise TypeError(
                f"expected {len(self.definition.inputs)} arguments "
                f"({', '.join(map(repr, self.definition.inputs))}), "
                f"got {len(args)}"
            )
        env = self.graph.run(
            self.params,
            have=dict(zip(self.definition.inputs, args, strict=True)),
            want=self.definition.outputs,
        )
        out = tuple(env[o] for o in self.definition.outputs)
        return out[0] if len(out) == 1 else out


@dataclass(frozen=True)
class Block[K: Hashable]:
    """A compute node in a [graph][klax.dag.Graph].

    Attributes:
        name: Name of the computation. Only used for visualizations.
        inputs: Variables the block consumes.
        outputs: Variables the block produces.
        fn: Callable implementing the block computation. It is called as
            `fn(params, subfunctions, inputs)` with the pytree of parameters,
            a tuple of [`GraphFunction`s][klax.dag.GraphFunction] (one per
            entry of `uses`) and a tuple of input values (one per entry of
            `inputs`). It returns a tuple of output values, one per entry of
            `outputs`.
        uses: A tuple of [`GraphFunctionDef`][klax.dag.GraphFunctionDef]s
            defining the [`GraphFunction`][klax.dag.GraphFunction]s used by this
            Block. This is useful, if the block needs to perform a function
            transformation (e.g. take the derivative) of a sub-graph of the
            overall graph.

    """

    name: str
    inputs: tuple[K, ...]
    outputs: tuple[K, ...]
    fn: Callable[
        [Any, tuple[GraphFunction[K], ...], tuple[Any, ...]], tuple[Any, ...]
    ]
    uses: tuple[GraphFunctionDef[K], ...]

    def __post_init__(self):
        if not self.outputs:
            raise ValueError(f"block {self.name!r} has no outputs")
        if len(set(self.outputs)) != len(self.outputs):
            raise ValueError(f"block {self.name!r} has duplicate outputs")
        if not callable(self.fn):
            raise TypeError(f"block {self.name!r}: fn must be callable")


@dataclass(frozen=True)
class Graph[K: Hashable]:
    """A directed acyclic bipartite graph defined by multiple [`Block`s][klax.dag.Block].

    The graph is generic over the variable key type `K`. Any hashable object
    can serve as a key, e.g. plain strings or [`Variable`][klax.dag.Variable]s.
    """

    blocks: tuple[Block[K], ...]

    def __post_init__(self):
        self._check_valid()
        self._hash

    @cached_property
    def _hash(self) -> int:
        return hash(self.blocks)

    def __hash__(self) -> int:
        return self._hash

    @cached_property  # stays hashable
    def producers(self) -> dict[K, int]:
        """Return the producer map.

        Raises:
            ValueError: If two blocks compute the same output variable.

        Returns:
            dict[K, int]: Map from variables to the index of the block
                that produces them.

        """
        producers = {}
        for i, block in enumerate(self.blocks):
            for variable in block.outputs:
                if variable in producers:
                    raise ValueError(f"Duplicate output {variable!r}")
                producers[variable] = i
        return producers

    @cached_property
    def _rank(self) -> dict[int, int]:
        """Return the topological ranks of each block.

        The topological ranks indicate the order in which the blocks should be
        executed so that all dependencies are satisfied.

        Raises:
            ValueError: If the graph is contains a cycle.

        Returns:
            dict[int, int]: Mapping from block index to its topological rank.

        """
        # Build the dependency graph: A directed graph, where each node is a
        # block and an edge A -> B indicates, that at least one of block A's
        # outputs is used by B.
        deps = {
            i: {self.producers[v] for v in b.inputs if v in self.producers}
            for i, b in enumerate(self.blocks)
        }
        try:
            order = tuple(TopologicalSorter(deps).static_order())
        except CycleError as e:
            cycle = " -> ".join(self.blocks[i].name for i in e.args[1])
            raise ValueError(f"cycle in graph: {cycle}") from e
        return {i: r for r, i in enumerate(order)}

    @cached_property
    def _plan_cache(self) -> dict:
        return {}

    def plan(self, have: Iterable[K], want: Iterable[K]) -> tuple[int, ...]:
        """Return a plan to compute `want` from `have`.

        A plan is a tuple of block indices in the order in which they should be
        executed.

        Args:
            have (Iterable[K]): Iterable of variables that are
                available.
            want (Iterable[K]): Iterable of variables that should be
                computed.

        Raises:
            ValueError: If `want` can't be computed from `have`.
            ValueError: If an intermediate variable must be computed, but is
                already in have.

        Returns:
            tuple[int, ...]: Tuple of block indices in the order in which they
                should be executed.

        """
        have, want = frozenset(tuple(have)), tuple(want)
        try:
            return self._plan_cache[have, want]
        except KeyError:
            result = self._plan(have, want)
            self._plan_cache[have, want] = result
            return result

    def _plan(self, have: frozenset[K], want: tuple[K, ...]) -> tuple[int, ...]:
        required_blocks: set[int] = set()
        seen_variables: set[K] = set()
        missing: set[K] = set()
        stack = list(want)
        while stack:
            v = stack.pop()
            if v in have or v in seen_variables:
                continue
            seen_variables.add(v)
            b = self.producers.get(v)
            if b is None:
                missing.add(v)
                continue
            required_blocks.add(b)
            stack.extend(self.blocks[b].inputs)

        if missing:
            raise ValueError(
                f"cannot compute {sorted(want, key=str)}: "
                f"missing {sorted(missing, key=str)}"
            )

        clash = {
            v: self.blocks[b].name
            for b in required_blocks
            for v in self.blocks[b].outputs
            if v in have
        }
        if clash:
            raise ValueError(
                f"supplied values would be overwritten by blocks: {clash}"
            )

        return tuple(sorted(required_blocks, key=self._rank.__getitem__))

    @cached_property
    def _subplans(self) -> dict[tuple[int, int], tuple[int, ...]]:
        """Compute the plan for the j-th sub-graph of the i-th block."""
        plans = {}
        for i, b in enumerate(self.blocks):
            for j, sf in enumerate(b.uses):
                try:
                    plans[i, j] = self.plan(sf.inputs, sf.outputs)
                except ValueError as e:
                    raise ValueError(
                        f"block {b.name!r}, sub-graph {j}: {e}"
                    ) from e
        return plans

    def _check_valid(self):
        # First, let's check that the overall graph is acyclic
        self._rank

        # Next, we compute the call graph. In this directed graph each node is a
        # block and an edge A -> B indicates that B uses A in at least one of
        # it's sub-graphs.
        calls = {
            i: {k for j in range(len(b.uses)) for k in self._subplans[i, j]}
            for i, b in enumerate(self.blocks)
        }
        # We now have to check if the call graph is acyclic. If it is not, then
        # there exists at least one block who's sub-graph requires the
        # exection of itself, which is not allowed.
        try:
            tuple(TopologicalSorter(calls).static_order())
        except CycleError as e:
            cycle = " -> ".join(self.blocks[i].name for i in e.args[1])
            raise ValueError(f"recursive sub-graph use: {cycle}") from e

    def build_graph_function(
        self, params: PyTree, defn: GraphFunctionDef[K]
    ) -> GraphFunction[K]:
        """Build a GraphFunction bound to the given parameters.

        Args:
            params (PyTree): Container of parameters
            defn (GraphFunctionDef): A definition of the function to build in
                terms of its inputs and outputs.

        Returns:
            GraphFunction: A graph function bound to the given parameters.

        """
        self.plan(defn.inputs, defn.outputs)  # Check
        return GraphFunction(params, self, defn)

    def run(
        self,
        params: PyTree,
        have: dict[K, Any],
        want: tuple[K, ...],
    ) -> dict[K, Any]:
        """Execute a graph computation.

        Args:
            params (PyTree): Container of parameters.
            have (dict[K, Any]): Avialable inputs in a dictionary, mapping
                each variable to the corresponding input object.
            want (tuple[K, ...]): Sequence of variables to compute.

        Returns:
            dict: A dictionary mapping the variables in want to
                their computed values.

        """
        env = dict(have)
        for b in self.plan(tuple(have.keys()), want):
            block = self.blocks[b]
            subfunctions = tuple(
                GraphFunction(params, self, d) for d in block.uses
            )
            input_values = tuple(env[i] for i in block.inputs)
            output_values = block.fn(params, subfunctions, input_values)
            for k, v in zip(block.outputs, output_values, strict=True):
                env[k] = v
        return {w: env[w] for w in want}


class GraphModel[K: Hashable](eqx.Module):
    """Parameters bound to a graph."""

    params: PyTree
    graph: Graph[K] = eqx.field(static=True)

    def run(self, have: dict[K, Any], want: tuple[K, ...]) -> dict[K, Any]:
        """Execute a graph computation.

        Args:
            have (dict[K, Any]): Avialable inputs in a dictionary,
                mapping each variable to the corresponding input object.
            want (tuple[K, ...]): Sequence of variables to compute.

        Returns:
            dict: A dictionary mapping the variables in want to
                their computed values.

        """
        return self.graph.run(self.params, have, want)

    def function(self, defn: GraphFunctionDef[K]) -> GraphFunction[K]:
        """Return a GraphFunction bound to the model's parameters.

        Args:
            defn (GraphFunctionDef[K]): Definition of the function in terms of
                its input and output variables.

        Raises:
            ValueError: If the outputs can't be computed from the inputs.

        Returns:
            GraphFunction[K]: Callable taking the input values positionally and
                returning the output value, or a tuple of output values if
                there are several.

        """
        return self.graph.build_graph_function(self.params, defn)
