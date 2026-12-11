# Let it snow

A train journey through a moonlit winter valley, rendered in Julia. It runs two ways.

## In the browser

https://ianbutterworth.github.io/let-it-snow/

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

## How the browser version is made

Both versions share the drawing code in `snow.jl`. To make the browser version, `web/build.jl`
patches that code and compiles it to WebAssembly with
[WasmTarget.jl](https://github.com/GroupTherapyOrg/WasmTarget.jl). It also makes the valley, which the
page downloads. The rest is in `web/`:

| File | What it does |
|---|---|
| `build.jl` | Makes the valley, patches `snow.jl` and compiles it |
| `frame.jl` | Draws each frame; JavaScript calls this |
| `renderer.jl` | Loads the valley and sets up drawing one strip of the picture |
| `web.jl` | Stores pixels in WebAssembly memory |
| `tables.jl` | Looks up some of the math from tables, for speed |
| `main.js` | Runs the page, and adds bloom, a vignette and tone mapping on the GPU |
| `worker.js` | Runs a copy of the Julia code, to draw one strip of the picture |
| `index.html` | The page |

Changes to the scene in `snow.jl` reach the browser on the next build. If a change removes a line
that `build.jl` patches, the build fails with an error. The terminal code, bloom, vignette and tone
mapping in `snow.jl` aren't used in the browser.
