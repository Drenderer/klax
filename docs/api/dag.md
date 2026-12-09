---
title: Graph-based Models
---

# Graph-based Models

Klax's DAG API lets you describe a computation as a directed acyclic graph
(DAG) of typed variables and reusable blocks. A block consumes input variables,
computes one or more output variables, and can call graph functions
representing subgraphs. A [`GraphModel`][klax.dag.GraphModel] pairs a graph
with its parameter PyTree, so the computation can be executed, differentiated,
batched, and compiled with JAX.

This is useful when a model is naturally a pipeline of distinct operations and
you want to be able to compute different outputs or intermediates in separate
calls without redefining the model.

## Core Concepts

- **Variable:** A named value in the graph, declared with
  [`Variable`][klax.dag.Variable]. The declaration serves both as type
  annotation in block functions and as key when running the graph.
- **Block:** A named computation with input and output variables and a
  callable that implements the computation.
- **Graph:** An immutable collection of blocks. It validates the graph, plans
  which blocks are needed for requested outputs, and executes that plan.
- **GraphModel:** An Equinox module that pairs a parameter PyTree with a graph.
  It provides convenient execution with the parameters already bound.
- **GraphFunction:** A callable view of part of a graph, bound to a parameter
  PyTree. Blocks can use these to apply transformations to subgraphs.

Variables connect blocks: the output variable of one block can be used as an
input variable by another. Variables that are not produced by any block are
graph inputs and must be supplied by the caller. The graph determines the
execution order from these dependencies; the order in which blocks are added
does not matter.

## Declaring Variables

A variable is declared as `Variable[type, name]` or
`Variable[type, name, space]`:

```python
from jax import Array
from jaxtyping import Float

from klax.dag import Variable

X = Variable[Array, "x"]
Scaled = Variable[Array, "x", "scaled"]
Y = Variable[Float[Array, ""], "y"]
```

- The **type** documents the variable's values. Static type checkers treat
  `Variable[T, ...]` as plain `T`, so block functions type-check as usual.
- The **name** is used for display, e.g. in error messages and
  visualizations.
- The optional **space** distinguishes variables of the same name, such as an
  input `x` in physical and in normalized units. This avoids names like
  `x_normalized` throughout a model.

Two declarations refer to the same variable if their name and space are equal;
the type is informational. Above, `X` and `Scaled` are distinct variables.

!!! tip
    Declare variables once at module level, as above, and reuse them. Avoid
    inline declarations like `x: Variable[Array, "x"]` in signatures of a
    module with `from __future__ import annotations`. There, all annotations
    are strings, and automatic fixes of linters (e.g. Ruff's `UP037`) may
    mistake the string `"x"` for a quoted type and remove its quotes.

## Building a Graph

[`GraphBuilder`][klax.dag.GraphBuilder] collects blocks through its `block`
decorator. A block is defined by the type annotations of the decorated
function:

- The first parameter receives the parameter PyTree.
- Every other parameter annotated with a variable is an input.
- The return annotation declares the output variable, or a `tuple` of output
  variables.

The function name is used as the block name unless `name` is provided.

```python
from typing import NamedTuple

import jax.numpy as jnp

from klax.dag import GraphBuilder, GraphModel


class Params(NamedTuple):
    scale: Array
    offset: Array


builder = GraphBuilder()


@builder.block
def scale_input(params: Params, x: X) -> Scaled:
    return params.scale * x


@builder.block(name="add offset")
def add_offset(params: Params, x: Scaled) -> Y:
    return jnp.sum(x + params.offset)


graph = builder.build()
params = Params(scale=jnp.array(2.0), offset=jnp.array(1.0))
model = GraphModel(params=params, graph=graph)
```

Each input value is passed to the parameter it annotates, so the order of the
parameters after `params` does not matter. Blocks without inputs, e.g. a block
that computes a matrix from parameters alone, are allowed. A function with one
output returns that value; a function with a `tuple` return annotation returns
a tuple in the same order:

```python
Mean = Variable[Float[Array, ""], "mean"]
Std = Variable[Float[Array, ""], "std"]


@builder.block
def statistics(params: Params, x: X) -> tuple[Mean, Std]:
    return jnp.mean(x), jnp.std(x)
```

The decorator returns the original Python function, so it can still be called
directly. It also appends the corresponding block to the builder. Call
`build()` after registering all blocks to create the graph. Alternatively,
[`block`][klax.dag.block] turns a function into a standalone
[`Block`][klax.dag.Block], which can be added with `add_block`.

### Graph Functions

A block can use subgraphs of the graph as functions. To request one, annotate a
parameter with `Callable[[inputs...], outputs]`, where the inputs and outputs
are variables:

```python
from collections.abc import Callable

import jax

Energy = Variable[Float[Array, ""], "energy"]
Force = Variable[Array, "force"]


@builder.block
def energy(params: Params, x: X) -> Energy:
    return params.scale * jnp.sum(x**2)


@builder.block
def force(params: Params, energy: Callable[[X], Energy], x: X) -> Force:
    return -jax.grad(energy)(x)
```

The block receives a [`GraphFunction`][klax.dag.GraphFunction] that accepts the
input values positionally, in the order of the `Callable`'s input list, and
returns the output value, or a tuple of values for a `tuple` of outputs.

The graph checks that requested subgraphs can be planned and rejects recursive
subgraph use. This makes dependencies explicit while allowing a block to use
JAX transformations such as `jax.grad` on a graph-defined function.

## Planning and Execution

`Graph.plan(have, want)` returns the indices of the blocks needed to compute
the requested variables, in execution order. `have` lists variables already
available; `want` lists variables to compute. Planning raises `ValueError` if
an input is missing or if a required block would overwrite a supplied value.
Graphs also reject cycles and duplicate output variables.

`Graph.run(params, have, want)` executes the plan and returns a dictionary
containing the requested variables. The variable declarations serve as keys:

```python
graph = builder.build()
model = GraphModel(params=params, graph=graph)

result = graph.run(params, have={X: jnp.array([1.0, 2.0])}, want=(Y,))
assert result[Y] == 8.0
```

`GraphModel` binds `params`, so callers do not need to pass them on every run:

```python
result = model.run(have={X: jnp.array([1.0, 2.0])}, want=(Y, Force))
# {Variable[Float[Array, ''], 'y']: Array(8., dtype=float32),
#  Variable[Array, 'force']: Array([-4., -8.], dtype=float32)}
```

Only requested variables are returned. Requesting a variable that is already
in `have` returns the supplied value without executing a producing block.
This is useful for partial computations and for reusing intermediate values.

`GraphModel.function(defn)` creates a [`GraphFunction`][klax.dag.GraphFunction]
bound to the model's current parameters. `defn` is a
[`GraphFunctionDef`][klax.dag.GraphFunctionDef] that lists the function's
input and output variables. Calling the resulting function returns the single
output directly, or a tuple when it has multiple outputs:

```python
from klax.dag import GraphFunctionDef

f = model.function(GraphFunctionDef(inputs=(X,), outputs=(Y,)))
assert f(jnp.array([1.0, 2.0])) == 8.0
```

!!! note
    The core classes [`Graph`][klax.dag.Graph] and [`Block`][klax.dag.Block]
    accept any hashable variable keys, e.g. plain strings, so graphs can also
    be assembled without the builder. Keys of a graph should be of a single,
    orderable type, because JAX sorts dictionary keys whenever a `have` or
    result dictionary crosses `jax.jit` or `jax.vmap`.
    [`VariableKey`][klax.dag.VariableKey]s, created by `Variable[...]`,
    satisfy this.

## JAX and Equinox

`GraphModel` is an `equinox.Module`. Its `params` field is part of the dynamic
PyTree, while its `graph` field is static. This is the central distinction for
JAX transformations:

- Array parameters remain ordinary dynamic values. They can be differentiated
  and updated without rebuilding the graph.
- The graph structure and block callables are static Python data. They are
  inspected while tracing to construct the computation, rather than passed as
  arrays to compiled code.

If the parameter PyTree contains Klax constraint wrappers, call
`klax.finalize(model)` to apply and unwrap them before inference. Finalization
returns an unconstrained PyTree, so keep the original model for further
training and finalize a separate copy after parameter updates.

Use `eqx.filter_jit` to compile a function that accepts a model and array
inputs:

```python
import equinox as eqx


@eqx.filter_jit
def predict(model, x):
    return model.run(have={X: x}, want=(Y,))[Y]


y = predict(model, jnp.array([1.0, 2.0]))
```

For repeated calls with the same PyTree structure and array shapes and dtypes,
JAX reuses the compiled trace. Updating parameter array values alone does not
require tracing the graph again. A new trace or compilation can still be
expected when input or parameter shapes/dtypes change, the PyTree structure
changes, static arguments change, or a different graph is used. As with other
JAX code, Python block functions execute during tracing; compiled calls run
the resulting device program.

The same structure works with Klax's training utilities. Define a custom loss
with [`klax.loss`][klax.loss], then use its `value_and_grad` method to compute
the loss and its gradient with respect to the model. The loss function returns
the loss value and a dictionary of auxiliary values:

```python
import klax


@klax.loss
def regression_loss(model, batch, run_state):
    x, target = batch
    prediction = jax.vmap(lambda sample: model.run({X: sample}, (Y,))[Y])(x)
    mse = jnp.mean(jnp.square(prediction - target))
    return mse, {"mse": mse}


loss_value, model_gradients = regression_loss.value_and_grad(
    model, (x_batch, y_batch), run_state=None
)
```

## Visualization

`to_dot(graph, have=..., want=...)` returns a Graphviz DOT description of the
graph. Without `want`, all blocks are drawn as active. If `want` is provided,
the same planning logic as `Graph.plan` is used: blocks outside the execution
plan are shown as inactive. Subgraphs used as graph functions are highlighted
with colors and links to the blocks that use them.

Variables are labeled `name (space): type`, with the type grayed out and the
space omitted if not given. Keys that are not declared with `Variable` are
labeled with `str(key)`.

```python
from klax.dag import to_dot

dot_source = to_dot(graph, have=(X,), want=(Y,))
```

The returned string can be rendered with Graphviz or included in a notebook
using a Graphviz integration.

`to_mermaid(graph, have=..., want=...)` takes the same arguments and returns a
[Mermaid](https://mermaid.js.org/) flowchart instead. Mermaid renders natively
in GitHub, GitLab, JupyterLab and MkDocs Material, so no Graphviz installation
is needed. Wrap the result in a ```` ```mermaid ```` code fence to embed it in
Markdown.

```python
from klax.dag import to_mermaid

mermaid_source = to_mermaid(graph, have=(X,), want=(Y,))
markdown = f"```mermaid\n{mermaid_source}\n```"
```

The Mermaid output follows the same drawing rules as `to_dot`, but Mermaid has
fewer styling options. Edges of a block that belongs to several subgraphs use
only the first subgraph's color, the "uses" rows inside a block are not
colored, and the dashed "uses" links take part in the layout.

## API Reference

::: klax.dag.GraphModel
	options:
		members:
			- run
			- function

::: klax.dag.Graph
	options:
		members:
			- plan
			- run
			- build_graph_function

::: klax.dag.GraphBuilder
	options:
		members:
			- __init__
			- add_block
			- block
			- build

::: klax.dag.Block
    options:
		members:
			- name
            - inputs
            - outputs
            - fn
            - uses

::: klax.dag.GraphFunctionDef
    options:
		members:
            - inputs
            - outputs

::: klax.dag.GraphFunction
    options:
		members:
            - __call__

::: klax.dag.Variable

::: klax.dag.VariableKey

::: klax.dag.block

::: klax.dag.to_dot

::: klax.dag.to_mermaid
