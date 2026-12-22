# Uncanny Lab

Make a video look slightly wrong. Two effects, both running in the browser:

* **Generation loss** passes each frame through an image model (TAESDXL) over
  and over until it dissolves.
* **Depth shift** estimates depth (Depth Anything V2 Small) and moves the camera.

Nothing is uploaded.

```sh
npm install
npm run dev      # http://localhost:3000
npm run build    # static site in out/
```

Pushing to `main` publishes it to GitHub Pages (`.github/workflows/pages.yml`).
See `THIRD_PARTY.md` for the models used.
