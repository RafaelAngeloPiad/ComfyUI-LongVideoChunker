# ComfyUI-LongVideoChunker

Run video-to-video models (built for **Wan 2.2 Animate**) on videos of **any length**, with a GPU
that can only handle a few seconds at a time and without running out of system RAM.

The video is never loaded whole. Each chunk's frames are read straight from the file with ffmpeg,
processed, written to disk, and freed. At the end the chunks are streamed into one mp4 with the
original audio. RAM use stays the same for a 10 s or a 10 min video.

## Install
- **ComfyUI Manager**: *Install via Git URL* → `https://github.com/RafaelAngeloPiad/ComfyUI-LongVideoChunker`
- **or manually**:
  ```
  cd ComfyUI/custom_nodes
  git clone https://github.com/RafaelAngeloPiad/ComfyUI-LongVideoChunker
  ```

Restart ComfyUI. Needs **ffmpeg** on PATH, or `imageio-ffmpeg` (installed with VideoHelperSuite).
The loop itself uses **ComfyUI-Easy-Use** (`forLoopStart` / `forLoopEnd`).

## Example: clothes swap on a long video
[`example_workflows/Wan22_Animate_ClothesSwap_LongVideo.json`](example_workflows/Wan22_Animate_ClothesSwap_LongVideo.json)
puts the outfit from a reference image on the person in your video, chunk by chunk, for any length:
DWPose for the motion, Segformer to find the clothes, Wan 2.2 Animate to redraw them, then one seamless mp4 with sound.
Turn on **preview** on the Plan node first to check ~1 s (original | mask | result) before the full render.
The READ ME note inside lists the models with download links. Missing packs: *Manager → Install Missing Custom Nodes*.

## Nodes (category: Long Video)
| Node | What it does |
|---|---|
| **Long Video: Plan** | Takes a core *Load Video*, counts frames at `fps`, works out the chunks. `start_seconds` / `max_seconds` pick a section. **preview** switch: render only `preview_frames` (17 ≈ 1 s) from `start_seconds`. Outputs `plan`, `chunks` (loop count), `total_frames`, `length` (frames per chunk; feed it to the model). |
| **Long Video: Load chunk frames** | Reads only chunk `index`'s frames, scaled and center-cropped to width × height. |
| **Long Video: Save chunk to disk** | Saves the finished chunk (dropping `trim` frames at the start) and returns its last `overlap` frames, to feed the next chunk's *continue motion*. **save_chunk_video**: also writes each chunk as its own mp4 the moment it is done (shown in the node) so you can watch progress. Optional `mask_preview` and `original` inputs. |
| **Long Video: Join chunks + audio** | Runs after the loop; streams all chunks into one mp4 with the source audio, plus an optional mask video. In preview mode it saves **original \| mask \| result** side by side. |

## Wiring (Wan 2.2 Animate)
1. **Load Video** → **Plan**. `chunks` → `forLoopStart.total`.
2. Loop `index` → **Load chunk frames** → your pose / mask / background nodes.
3. Plan `length` → `WanAnimateToVideo.length`; loop `value1` → `continue_motion`.
4. Decoded images + Wan Animate `trim_image` → **Save chunk** → `last_frames` → `forLoopEnd.initial_value1`.
5. `forLoopEnd` output → **Join** `after`.

## How the joins stay seamless
Chunk *k* covers source frames `[k·(L−O), k·(L−O)+L)` (L = chunk length, O = overlap = 5).
Each chunk continues from the previous chunk's last 5 frames (Wan Animate `continue_motion`,
`continue_motion_max_frames = 5`); those 5 frames are made again and dropped before saving.
Keep **overlap on Plan = continue_motion_max_frames on Wan Animate = 5**.

## Preview mode
Check your settings before a long render: turn **preview** on, set `start_seconds` to a hard moment,
run, and look at the side-by-side video. Turn it off for the full video with the same settings.

## License
MIT
