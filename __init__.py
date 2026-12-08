"""Long Video: process a video of any length in chunks without holding it in RAM.

Plan       -> counts the frames (at the target fps) and the number of chunks.
Load chunk -> reads only that chunk's frames from the file with ffmpeg (scaled + center-cropped).
Save chunk -> writes the finished chunk to disk (uint8) and returns its last frames for the next chunk.
Join       -> streams all chunks from disk into one mp4 with the original audio.

Preview switch (Plan): renders only preview_frames (17 = ~1 s) from start_seconds, one chunk, and Join
saves original | mask | final side by side, to tune the mask with the exact same settings.

Chunk k covers source frames [k*(L-O), k*(L-O)+L), L = chunk length, O = overlap (5, Wan Animate's
continue_motion). The first O frames of every chunk after the first are re-made and dropped.
"""
import os, glob, shutil, hashlib, subprocess
import numpy as np
import torch
import folder_paths


def _ffmpeg():
    exe = shutil.which('ffmpeg')
    if exe:
        return exe
    import imageio_ffmpeg
    return imageio_ffmpeg.get_ffmpeg_exe()


def _video_path(video):
    if hasattr(video, 'get_stream_source'):
        src = video.get_stream_source()
        if isinstance(src, str):
            return src
    for v in vars(video).values():
        if isinstance(v, str) and os.path.isfile(v):
            return v
    raise ValueError('Long Video: could not find the file path. Load the video with the core "Load Video" node.')


def _src_input(plan):
    a = []
    if plan['start'] > 0:
        a += ['-ss', str(plan['start'])]
    if plan['max_seconds'] > 0:
        a += ['-t', str(plan['max_seconds'])]
    return a + ['-i', plan['path']]


def _src_args(plan):
    return [_ffmpeg(), '-v', 'error', '-nostdin'] + _src_input(plan)


class RafLongVideoPlan:
    @classmethod
    def INPUT_TYPES(cls):
        return {'required': {
            'video': ('VIDEO',),
            'chunk_length': ('INT', {'default': 81, 'min': 9, 'max': 257, 'step': 4,
                                     'tooltip': 'Frames per chunk (4n+1). 81 = 5 s at 16 fps.'}),
            'fps': ('FLOAT', {'default': 16.0, 'min': 1.0, 'max': 60.0, 'step': 1.0}),
            'overlap': ('INT', {'default': 5, 'min': 1, 'max': 16,
                                'tooltip': 'Must match continue_motion_max_frames on Wan Animate (5).'}),
            'start_seconds': ('FLOAT', {'default': 0.0, 'min': 0.0, 'max': 36000.0, 'step': 0.5}),
            'max_seconds': ('FLOAT', {'default': 0.0, 'min': 0.0, 'max': 36000.0, 'step': 0.5,
                                      'tooltip': '0 = to the end. Set e.g. 10 to test the look on a short piece.'}),
            'preview': ('BOOLEAN', {'default': False, 'label_on': 'PREVIEW (short piece only)', 'label_off': 'full video',
                                    'tooltip': 'ON: render only preview_frames from start_seconds and save original | mask | final side by side.'}),
            'preview_frames': ('INT', {'default': 17, 'min': 9, 'max': 257, 'step': 4,
                                       'tooltip': '4n+1. 17 = ~1 s, 33 = ~2 s at 16 fps.'}),
        }}

    RETURN_TYPES = ('RAF_LONGVIDEO', 'INT', 'INT', 'INT')
    RETURN_NAMES = ('plan', 'chunks', 'total_frames', 'length')
    FUNCTION = 'run'
    CATEGORY = 'Long Video'

    def run(self, video, chunk_length, fps, overlap, start_seconds, max_seconds, preview=False, preview_frames=17):
        path = _video_path(video)
        if preview:  # one short chunk; read only a little past it
            chunk_length = preview_frames
            max_seconds = preview_frames / fps + 1.0
        plan = {'path': path, 'fps': fps, 'start': start_seconds, 'max_seconds': max_seconds,
                'chunk_length': chunk_length, 'overlap': overlap, 'preview': bool(preview)}
        # exact frame count after the fps filter (decodes at 8x8 gray: tiny and quick)
        out = subprocess.run(_src_args(plan) + ['-vf', f'fps={fps},scale=8:8', '-f', 'rawvideo',
                                                '-pix_fmt', 'gray', '-'], capture_output=True, check=True).stdout
        n = len(out) // 64
        if n == 0:
            raise ValueError('Long Video: no frames found (check start_seconds / the file).')
        if preview:
            n = min(n, chunk_length)
        step = chunk_length - overlap
        chunks = 1 if preview else max(1, (n - overlap + step - 1) // step)
        key = hashlib.md5(f'{path}|{os.path.getmtime(path)}|{fps}|{start_seconds}|{max_seconds}|{chunk_length}|{overlap}|{preview}'
                          .encode()).hexdigest()[:10]
        plan.update(total_frames=n, chunks=chunks,
                    dir=os.path.join(folder_paths.get_temp_directory(), 'raf_longvideo', key))
        os.makedirs(plan['dir'], exist_ok=True)
        if preview:
            print(f'[Long Video] PREVIEW: {n} frames from {start_seconds} s (original | mask | final)')
        else:
            print(f'[Long Video] {n} frames at {fps} fps -> {chunks} chunk(s) of {chunk_length}')
        return (plan, chunks, n, chunk_length)


class RafLongVideoLoadChunk:
    @classmethod
    def INPUT_TYPES(cls):
        return {'required': {
            'plan': ('RAF_LONGVIDEO',),
            'index': ('INT', {'default': 0, 'min': 0, 'max': 100000}),
            'width': ('INT', {'default': 480, 'min': 16, 'max': 4096, 'step': 16}),
            'height': ('INT', {'default': 832, 'min': 16, 'max': 4096, 'step': 16}),
        }}

    RETURN_TYPES = ('IMAGE',)
    RETURN_NAMES = ('frames',)
    FUNCTION = 'run'
    CATEGORY = 'Long Video'

    def run(self, plan, index, width, height):
        L, O = plan['chunk_length'], plan['overlap']
        first = index * (L - O)
        last = min(first + L, plan['total_frames']) - 1
        vf = (f"fps={plan['fps']},select='between(n,{first},{last})',"
              f"scale={width}:{height}:force_original_aspect_ratio=increase:flags=lanczos,crop={width}:{height}")
        raw = subprocess.run(_src_args(plan) + ['-vf', vf, '-vsync', '0', '-f', 'rawvideo', '-pix_fmt', 'rgb24', '-'],
                             capture_output=True, check=True).stdout
        frames = np.frombuffer(raw, np.uint8).reshape(-1, height, width, 3)
        if len(frames) == 0:
            raise ValueError(f'Long Video: chunk {index} has no frames.')
        if len(frames) < L:  # last chunk: repeat the last frame so every chunk has the same length
            frames = np.concatenate([frames, np.repeat(frames[-1:], L - len(frames), 0)])
        print(f'[Long Video] chunk {index + 1}/{plan["chunks"]}: source frames {first}-{last}')
        return (torch.from_numpy(frames.copy()).float().div_(255.0),)


class RafLongVideoSaveChunk:
    @classmethod
    def INPUT_TYPES(cls):
        return {'required': {
            'plan': ('RAF_LONGVIDEO',),
            'index': ('INT', {'default': 0, 'min': 0, 'max': 100000}),
            'images': ('IMAGE',),
            'trim': ('INT', {'default': 0, 'min': 0, 'max': 1000,
                             'tooltip': 'Frames to drop at the start (Wan Animate trim_image).'}),
            'save_chunk_video': ('BOOLEAN', {'default': True, 'label_on': 'also save each chunk as mp4', 'label_off': 'off',
                                             'tooltip': 'Watch each chunk as soon as it is done. The final joined video is made either way.'}),
            'chunk_prefix': ('STRING', {'default': 'Wan/chunks/animate_chunk'}),
        }, 'optional': {
            'mask_preview': ('IMAGE',),
            'original': ('IMAGE', {'tooltip': 'The chunk frames; only stored in preview mode.'}),
        }}

    RETURN_TYPES = ('IMAGE',)
    RETURN_NAMES = ('last_frames',)
    FUNCTION = 'run'
    CATEGORY = 'Long Video'

    @classmethod
    def IS_CHANGED(cls, **kw):
        return float('nan')

    def run(self, plan, index, images, trim, save_chunk_video=True, chunk_prefix='Wan/chunks/animate_chunk',
            mask_preview=None, original=None):
        to8 = lambda t: t.clamp(0, 1).mul(255).round().to(torch.uint8).cpu().numpy()
        frames = to8(images[trim:])
        np.save(os.path.join(plan['dir'], f'chunk_{index:05d}.npy'), frames)
        ui = None
        if save_chunk_video and not plan.get('preview'):
            h, w = frames.shape[1:3]
            out_dir, name, counter, subfolder, _ = folder_paths.get_save_image_path(
                chunk_prefix, folder_paths.get_output_directory(), w, h)
            if index == 0 or 'chunk_counter' not in plan:  # one run number for all chunks of this run
                plan['chunk_counter'] = counter
            fname = f'{name}_{plan["chunk_counter"]:05}_chunk{index + 1:03d}of{plan["chunks"]:03d}.mp4'
            p = subprocess.Popen([_ffmpeg(), '-v', 'error', '-y', '-f', 'rawvideo', '-pix_fmt', 'rgb24', '-s', f'{w}x{h}',
                                  '-r', str(plan['fps']), '-i', '-', '-c:v', 'libx264', '-crf', '19',
                                  '-pix_fmt', 'yuv420p', os.path.join(out_dir, fname)], stdin=subprocess.PIPE)
            p.stdin.write(np.ascontiguousarray(frames).tobytes())
            p.stdin.close()
            if p.wait() == 0:
                print(f'[Long Video] chunk {index + 1}/{plan["chunks"]} saved: {subfolder}/{fname}')
                ui = {'images': [{'filename': fname, 'subfolder': subfolder, 'type': 'output', 'format': 'video/h264-mp4'}],
                      'animated': (True,)}
        del frames
        if mask_preview is not None:
            np.save(os.path.join(plan['dir'], f'mask_{index:05d}.npy'), to8(mask_preview[trim:]))
        if plan.get('preview') and original is not None:
            np.save(os.path.join(plan['dir'], f'orig_{index:05d}.npy'), to8(original[trim:]))
        last = (images[-plan['overlap']:].clone(),)
        return {'ui': ui, 'result': last} if ui else last


class RafLongVideoJoin:
    @classmethod
    def INPUT_TYPES(cls):
        return {'required': {
            'plan': ('RAF_LONGVIDEO',),
            'after': ('*', {'tooltip': 'Connect the loop end, so this runs after the last chunk.'}),
            'filename_prefix': ('STRING', {'default': 'Wan/animate_long'}),
            'crf': ('INT', {'default': 19, 'min': 0, 'max': 51}),
            'save_mask_video': ('BOOLEAN', {'default': True}),
        }}

    RETURN_TYPES = ()
    OUTPUT_NODE = True
    FUNCTION = 'run'
    CATEGORY = 'Long Video'

    @classmethod
    def IS_CHANGED(cls, **kw):
        return float('nan')

    @classmethod
    def VALIDATE_INPUTS(cls, input_types):
        return True

    def _write(self, plan, patterns, prefix, crf, audio):
        if isinstance(patterns, str):
            patterns = [patterns]
        files = [[os.path.join(plan['dir'], p % i) for p in patterns] for i in range(plan['chunks'])]
        missing = [f for row in files for f in row if not os.path.exists(f)]
        if missing:
            raise ValueError(f'Long Video: missing chunk files: {missing[:3]}')
        h, w = np.load(files[0][0], mmap_mode='r').shape[1:3]
        w *= len(patterns)  # several patterns = placed side by side
        out_dir, name, counter, subfolder, _ = folder_paths.get_save_image_path(
            prefix, folder_paths.get_output_directory(), w, h)
        fname = f'{name}_{counter:05}_.mp4'
        args = [_ffmpeg(), '-v', 'error', '-y', '-f', 'rawvideo', '-pix_fmt', 'rgb24', '-s', f'{w}x{h}',
                '-r', str(plan['fps']), '-i', '-']
        if audio:
            args += _src_input(plan) + ['-map', '0:v', '-map', '1:a?', '-c:a', 'aac', '-shortest']
        args += ['-c:v', 'libx264', '-crf', str(crf), '-pix_fmt', 'yuv420p', os.path.join(out_dir, fname)]
        p = subprocess.Popen(args, stdin=subprocess.PIPE)
        left = plan['total_frames']
        for row in files:
            if left <= 0:
                break
            parts = [np.load(f) for f in row]
            m = min(len(a) for a in parts)
            arr = np.concatenate([a[:m] for a in parts], axis=2)[:left] if len(parts) > 1 else parts[0][:left]
            del parts
            p.stdin.write(np.ascontiguousarray(arr).tobytes())
            left -= len(arr)
            del arr
        p.stdin.close()
        if p.wait() != 0:
            raise RuntimeError('Long Video: ffmpeg failed while joining.')
        return {'filename': fname, 'subfolder': subfolder, 'type': 'output', 'format': 'video/h264-mp4'}

    def run(self, plan, after, filename_prefix, crf, save_mask_video):
        if plan.get('preview'):
            have = [p for p in ('orig_%05d.npy', 'mask_%05d.npy') if os.path.exists(os.path.join(plan['dir'], p % 0))]
            results = [self._write(plan, have + ['chunk_%05d.npy'], filename_prefix + '_preview', crf, True)]
        else:
            results = [self._write(plan, 'chunk_%05d.npy', filename_prefix, crf, True)]
        if not plan.get('preview') and save_mask_video and os.path.exists(os.path.join(plan['dir'], 'mask_00000.npy')):
            results.append(self._write(plan, 'mask_%05d.npy', filename_prefix + '_mask', crf, False))
        for f in glob.glob(os.path.join(plan['dir'], '*.npy')):
            os.remove(f)
        print(f'[Long Video] saved {results[0]["subfolder"]}/{results[0]["filename"]}')
        return {'ui': {'images': results, 'animated': (True,)}}


NODE_CLASS_MAPPINGS = {
    'RafLongVideoPlan': RafLongVideoPlan,
    'RafLongVideoLoadChunk': RafLongVideoLoadChunk,
    'RafLongVideoSaveChunk': RafLongVideoSaveChunk,
    'RafLongVideoJoin': RafLongVideoJoin,
}
NODE_DISPLAY_NAME_MAPPINGS = {
    'RafLongVideoPlan': 'Long Video: Plan (count frames + chunks)',
    'RafLongVideoLoadChunk': 'Long Video: Load chunk frames',
    'RafLongVideoSaveChunk': 'Long Video: Save chunk to disk',
    'RafLongVideoJoin': 'Long Video: Join chunks + audio',
}
