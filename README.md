# Polaris

Polaris is a library of first-order optimizers for Nx. It uses the ideas of the [Optax](https://github.com/google-deepmind/optax) library.

Polaris has these optimizers:

* Adabelief
* Adagrad
* Adam
* Adamw
* Lamb
* Noisy SGD
* Radam
* RMSProp
* SGD
* Yogi

## Installation

Add `polaris` to the list of dependencies in `mix.exs`:

```elixir
def deps do
  [
    {:polaris, "~> 0.2"}
  ]
end
```

## Example

An optimizer is a tuple of two functions, `{init_fn, update_fn}`. The function `init_fn` makes the state of the optimizer. The function `update_fn` uses the gradients to make the updates.

```elixir
params = %{"w" => Nx.tensor([1.0, 2.0])}
gradients = %{"w" => Nx.tensor([0.1, -0.2])}

{init_fn, update_fn} = Polaris.Optimizers.adam(learning_rate: 0.01)

state = init_fn.(params)
{updates, _state} = update_fn.(gradients, state, params)

# Outside of `defn`, `apply_updates/3` needs an empty map as the third argument.
Polaris.Updates.apply_updates(params, updates, %{})
```

## Documentation

The documentation is on [HexDocs](https://hexdocs.pm/polaris). These guides show how to use Polaris:

* [Polaris without Axon](https://hexdocs.pm/polaris/polaris_without_axon.html)
* [Compose updates and schedules](https://hexdocs.pm/polaris/compose_updates_and_schedules.html)
* [Polaris with Axon](https://hexdocs.pm/polaris/polaris_with_axon.html)

## License

Copyright (c) 2023 Sean Moriarity

Licensed under the Apache License, Version 2.0 (the "License"); you may not use this file except in compliance with the License. You may obtain a copy of the License at http://www.apache.org/licenses/LICENSE-2.0

Unless required by applicable law or agreed to in writing, software distributed under the License is distributed on an "AS IS" BASIS, WITHOUT WARRANTIES OR CONDITIONS OF ANY KIND, either express or implied. See the License for the specific language governing permissions and limitations under the License.
