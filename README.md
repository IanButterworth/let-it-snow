# Let it snow

A train journey through a moonlit winter valley, rendered in Julia. It runs two ways.

## In the browser

https://ianbutterworth.github.io/let-it-snow/

The drawing code in `snow.jl` is compiled to WebAssembly by
[WasmTarget.jl](https://github.com/GroupTherapyOrg/WasmTarget.jl). Web workers each draw a strip of
the picture, and the GPU adds bloom and tone mapping.

Use the up and down arrow keys to change the train's speed, and F for full screen.

To build the page into `web/dist` with Julia 1.13 and serve it at http://localhost:8000:

```
julia --project=web -e 'using Pkg; Pkg.instantiate()'
julia -t auto --project=web web/build.jl
python3 -m http.server -d web/dist
```

Pushing to `main` builds and deploys the page.

## In the terminal

In a terminal that supports Sixel graphics, such as iTerm2, WezTerm or Windows Terminal:

```
julia -t auto snow.jl
```

Use the up and down arrow keys to change the train's speed, and `q` to quit.
