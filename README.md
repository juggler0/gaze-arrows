# Gaze arrows

A web page that draws a thin line showing where each person in a video, photo or webcam image is looking. Everything runs in the visitor's browser. Footage is never uploaded.

Live page: https://juggler0.github.io/gaze-arrows/

## Put it online with GitHub Pages

1. Create a new public repository on github.com, for example `gaze-arrows`.
2. Choose **Add file > Upload files** and drag in everything from this folder, including the `licenses` folder. Commit. If the upload stalls, add the files in two or three batches.
3. Go to **Settings > Pages**. Under **Source** choose **Deploy from a branch**, then branch `main` and folder `/ (root)`. Save.
4. After a few minutes the page is at `https://juggler0.github.io/gaze-arrows/`.

Opening `index.html` by double-clicking does not work, because browsers block model files outside a website. To try it locally, run `python3 -m http.server` in this folder and open `http://localhost:8000`.

## How it works

| File | What it does |
|---|---|
| `index.html` | The page: playback, tracking, drawing, saving |
| `worker.js` | Runs the models in the background |
| `face.json` | YuNet, finds faces |
| `gaze.json` | MobileGaze, reads the direction of the eyes |
| `target.json` | Gaze-LLE-DINOv3 (Femto), finds what someone looks at |
| `cpu.wasm`, `gpu.wasm.1`, `gpu.wasm.2`, `ort-*.js`, `*-loader.js` | ONNX Runtime Web. `gpu.wasm` is split in two to stay under GitHub's 25 MB limit for uploads in the browser |
| `mp4-writer.js` | Writes the saved video |
| `example.mp4`, `example.jpg` | The before and after example at the bottom of the page. One video holds both versions, stacked, so they stay in sync. Original video by [Pavel Danilyuk on Pexels](https://www.pexels.com/video/a-businessman-having-a-meeting-in-the-restaurant-7426759/) |

The direction of the eyes leads, and the scene model decides where the line stops. Only when the eyes cannot be read (for example under a cap) and the scene model is very sure does the scene take over. The button **Help with hidden eyes** switches that off.

## Visitor counter

The page counts visits with Cloudflare Web Analytics (cookieless). It records page visits only, never the footage. The snippet is at the end of `index.html`. If you copy this project, remove it or use your own token.

## Limits

- Lines are estimates and can be wrong. Do not use them to judge attention, honesty or behaviour.
- Only use footage of people who agree to it.
- Saved videos have no sound.

## Licences

The software parts are free to use (MIT, and the Open Font License for the font). See the `licenses` folder. MobileGaze was trained on the Gaze360 dataset, which is for non-commercial research use only. Check this before any commercial use.
