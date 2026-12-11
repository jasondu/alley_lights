"""Extract linear-light layers from the original 1536×864 composition."""
import json
from pathlib import Path

import numpy as np
from PIL import Image, ImageDraw
from scipy import ndimage as ndi
from skimage.registration import phase_cross_correlation

ROOT = Path(__file__).resolve().parents[1]
SOURCE = ROOT / 'images'
OUTPUT = ROOT / 'docs/layers'
EXTENSIONS = {'.png', '.jpg', '.jpeg', '.webp'}
NAMES = ['たばこ看板', '裸電球', '自販機', '二階の窓', '街灯', '遠くの街灯']

# Coordinates on the reference image, including walls and wet-road reflections.
REGIONS = [
    [(358, 290), (556, 308), (568, 433), (548, 555), (387, 654), (354, 484)],
    [(524, 269), (673, 282), (698, 420), (689, 676), (581, 709), (533, 603)],
    [(659, 392), (866, 394), (901, 561), (949, 608), (950, 855), (506, 863),
     (518, 740), (649, 630)],
    [(582, 14), (671, 49), (738, 94), (749, 222), (643, 209), (566, 143)],
    [(944, 147), (1200, 177), (1162, 420), (1340, 536), (1377, 810),
     (1280, 863), (789, 863), (826, 655), (903, 523), (870, 361), (891, 235)],
    [(1127, 368), (1178, 336), (1264, 337), (1312, 486), (1337, 521),
     (1301, 669), (1244, 785), (1104, 758), (1064, 687), (1086, 577), (1146, 500)],
]
CORES = [(485, 337, 552, 421), (610, 349, 640, 382), (678, 415, 857, 665),
         (594, 33, 740, 177), (1087, 238, 1141, 283), (1194, 366, 1218, 394)]


def to_linear(rgb):
    return np.where(rgb <= .04045, rgb / 12.92, ((rgb + .055) / 1.055) ** 2.4)


def to_bytes(linear):
    linear = np.clip(linear, 0, 1)
    return np.rint(255 * np.where(linear <= .0031308, 12.92 * linear,
                                  1.055 * linear ** (1 / 2.4) - .055)).astype(np.uint8)


def region(points, size, feather=15):
    mask = Image.new('L', size)
    ImageDraw.Draw(mask).polygon(points, fill=1)
    return np.clip(ndi.distance_transform_edt(np.asarray(mask)) / feather, 0, 1).astype(np.float32)


def clean_layer(delta, mask, core):
    luminance = delta @ np.array([.2126, .7152, .0722], dtype=np.float32)
    # Use a locally smoothed signal to find coherent highlights and broad spill.
    support = ndi.gaussian_filter(luminance, 1.4) > .0035
    labels, count = ndi.label(support, structure=np.ones((3, 3)))
    energy = np.bincount(labels.ravel(), weights=luminance.ravel(), minlength=count + 1)
    energy[0] = 0
    keep = energy >= max(energy.sum() * .004, .035)
    x0, y0, x1, y1 = core
    keep[np.unique(labels[y0:y1, x0:x1])] = True
    keep[0] = False
    coherent = ndi.gaussian_filter(ndi.maximum_filter(keep[labels], 7).astype(np.float32), 2)
    coherent[y0:y1, x0:x1] = 1
    return delta * (coherent * mask)[..., None]


def main():
    paths = []
    for index in range(1, 8):
        files = sorted(p for p in SOURCE.iterdir()
                       if p.stem.startswith(f'{index:02}') and p.suffix.lower() in EXTENSIONS)
        if len(files) != 1:
            raise ValueError(f'Expected one source for {index:02}: {files}')
        paths.append(files[0])

    OUTPUT.mkdir(parents=True, exist_ok=True)
    with Image.open(paths[0]) as original:
        size = original.size
        original_bytes = np.asarray(original.convert('RGB'))
    if size != (1536, 864):
        raise ValueError('Region coordinates require the supplied 1536×864 reference.')
    base = to_linear(original_bytes.astype(np.float32) / 255)
    stable = np.zeros(base.shape[:2], dtype=bool)
    stable[55:780, 25:340] = True
    stable[38:510, 1380:1518] = True
    gray_weights = np.array([.2126, .7152, .0722], dtype=np.float32)
    # Fixed unlit facade and textured shutter minimize interference from edited lights.
    alignment = np.s_[72:699, 45:337]
    rows = []
    reconstructed = []
    bulb = None
    for i, path in enumerate(paths[1:]):
        with Image.open(path) as image:
            edited_native = np.asarray(image.convert('RGB'), dtype=np.float32) / 255
        edited_native = to_linear(edited_native)
        edited = np.stack([
            np.asarray(Image.fromarray(edited_native[..., c]).resize(size, Image.Resampling.LANCZOS))
            for c in range(3)
        ], axis=-1)
        reference_gray = base[alignment] @ gray_weights
        edited_gray = edited[alignment] @ gray_weights
        window = np.outer(np.hanning(reference_gray.shape[0]), np.hanning(reference_gray.shape[1]))
        def registration_signal(gray):
            return ((gray - ndi.gaussian_filter(gray, 2.5)) * window).astype(np.float32)
        shift, _, _ = phase_cross_correlation(
            registration_signal(reference_gray), registration_signal(edited_gray),
            upsample_factor=50, normalization=None)
        edited = ndi.shift(edited, (*shift, 0), order=1, mode='nearest', prefilter=False)
        valid = stable & (edited.min(axis=-1) > .006) & (base.max(axis=-1) < .85)
        gain = np.median(base[valid] / edited[valid], axis=0)
        corrected = np.clip(edited * gain, 0, 1)
        mask = region(REGIONS[i], size, feather=29 if i >= 4 else 15)
        delta = np.maximum(base - corrected, 0)
        # 04, 05 and 07 also turn off the bare bulb. Remove its contribution
        # from those differences wherever their spatial masks overlap.
        if i in (2, 3, 5):
            delta = np.maximum(delta - bulb, 0)
        layer = clean_layer(delta, mask, CORES[i])

        far_head_fix = False
        if i == 5:
            head = np.s_[371:382, 1200:1214]
            if np.max(corrected[head] @ gray_weights) > .24:
                y, x = np.ogrid[:size[1], :size[0]]
                weight = np.clip((1.35 - np.sqrt(((x - 1208) / 12) ** 2 +
                                                  ((y - 376) / 7) ** 2)) / .45, 0, 1)
                layer = np.maximum(layer, np.maximum(base - .075, 0) * weight[..., None])
                far_head_fix = True

        # Pack each channel as exact 16-bit UNORM for compact, lossless PNG transport.
        packed = np.rint(np.clip(layer, 0, 1) * 65535).astype(np.uint16)
        halves = np.concatenate([packed >> 8, packed & 255], axis=1).astype(np.uint8)
        Image.fromarray(halves).save(OUTPUT / f'{i+1:02}.png')
        layer = packed.astype(np.float32) / 65535
        if i == 1:
            bulb = layer
        reconstructed.append(layer)
        rows.append(dict(file=path.name, lamp=NAMES[i], dy=float(shift[0]), dx=float(shift[1]),
                         gain=gain.tolist(), far_head_fix=far_head_fix))

    layer_sum = np.sum(reconstructed, axis=0)
    all_on = to_bytes(np.maximum(base + 0 * layer_sum, 0))
    all_off = to_bytes(np.maximum(base - layer_sum, 0))
    difference = int(np.abs(all_on.astype(int) - original_bytes).max())
    assert difference == 0
    assert np.array_equal(all_off[np.all(layer_sum == 0, axis=-1)],
                          original_bytes[np.all(layer_sum == 0, axis=-1)])
    Image.fromarray(all_on).save(ROOT / 'all-on.png')
    Image.fromarray(all_off).save(ROOT / 'all-off.png')
    (ROOT / 'measurements.json').write_text(json.dumps(
        dict(reference=paths[0].name, width=size[0], height=size[1],
             max_pixel_difference=difference, layers=rows), ensure_ascii=False, indent=2) + '\n')


if __name__ == '__main__':
    main()
