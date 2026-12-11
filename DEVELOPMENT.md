# Rain Alley Relight

Start locally with Node.js 20.19+ or 22.12+:

```sh
npm ci
npm run dev
```

Run `npm run build` to generate the portable site in `dist/`. Serve `dist/` over HTTP to preview the production build. GitHub Pages serves the checked-in build from `docs/` on `main`.

The seven source photographs are in `images/`. `docs/Image/01.webp` duplicates the original for the deployed site. To regenerate the linear light layers and the comparison PNGs, install the packages in `requirements.txt` and run `python3 scripts/extract.py`. The script updates `docs/layers/` and `measurements.json`.

When publishing a new build, update `docs/index.html` and `docs/assets/` from `dist/`. Add `?renderer=webgl` to force the WebGL 2 renderer.
