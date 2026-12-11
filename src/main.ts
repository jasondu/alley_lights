import { weather } from './weather';
import {
  WebGPURenderer, MeshBasicNodeMaterial, DataTexture, Mesh, PlaneGeometry,
  Scene, OrthographicCamera, RGBAFormat, UnsignedByteType,
  NearestFilter, SRGBColorSpace, NoColorSpace,
} from 'three/webgpu';
import { vec2, texture, uv, uniform, max, min, mix, pow, step } from 'three/tsl';
import './style.css';

const width = 1536;
const height = 864;
const lamps = ['烟草店招牌', '裸灯泡', '自动售货机', '二楼窗户', '巷中路灯', '远处路灯'];
const weights = lamps.map(() => uniform(0));
const sliders = document.querySelector<HTMLDivElement>('#sliders')!;
const controls = document.querySelector<HTMLFieldSetElement>('#controls')!;
const status = document.querySelector<HTMLParagraphElement>('#status')!;
const container = document.querySelector<HTMLElement>('#scene')!;
const orbColor = document.querySelector<HTMLInputElement>('#orbColor')!;
function syncSwatch() {
  orbColor.parentElement!.style.setProperty('--orb-color', orbColor.value);
}
orbColor.addEventListener('input', syncSwatch);
orbColor.addEventListener('change', syncSwatch);
syncSwatch();

const panel = document.querySelector<HTMLDetailsElement>('#panel')!;
const portrait = window.matchMedia('(orientation: portrait)');
function positionPanel() {
  panel.open = portrait.matches;
}
positionPanel();
portrait.addEventListener('change', positionPanel);

let renderer: WebGPURenderer;
let render = () => {};
let sequenceTimer: number | undefined;

const inputs = lamps.map((lamp, i) => {
  const row = document.createElement('div');
  row.className = 'slider';
  const label = document.createElement('label');
  const input = document.createElement('input');
  const output = document.createElement('output');
  input.id = `lamp-${i + 1}`;
  input.type = 'range';
  input.min = '0';
  input.max = '1';
  input.step = '.01';
  input.value = '0';
  label.htmlFor = input.id;
  label.textContent = lamp;
  output.htmlFor.add(input.id);
  output.value = '0%';
  input.addEventListener('pointerdown', () => clearTimeout(sequenceTimer));
  input.addEventListener('input', () => {
    clearTimeout(sequenceTimer);
    setLamp(i, input.valueAsNumber);
  });
  row.append(label, input, output);
  sliders.append(row);
  return { input, output };
});

function setLamp(i: number, value: number) {
  weights[i].value = value;
  inputs[i].input.value = String(value);
  inputs[i].output.value = `${Math.round(value * 100)}%`;
  render();
}

function setAll(value: number) {
  lamps.forEach((_, i) => setLamp(i, value));
}

document.querySelector('#off')!.addEventListener('click', () => {
  clearTimeout(sequenceTimer);
  setAll(0);
});
document.querySelector('#reset')!.addEventListener('click', () => {
  clearTimeout(sequenceTimer);
  setAll(1);
});
function playSequence() {
  clearTimeout(sequenceTimer);
  setAll(0);
  const light = (i: number) => {
    setLamp(i, 1);
    if (i + 1 < lamps.length) sequenceTimer = window.setTimeout(() => light(i + 1), 400);
  };
  sequenceTimer = window.setTimeout(() => light(0), 400);
}
document.querySelector('#sequence')!.addEventListener('click', playSequence);

async function readPixels(path: string, packed: boolean) {
  const response = await fetch(import.meta.env.BASE_URL + path);
  if (!response.ok) throw new Error(`HTTP ${response.status}: ${path}`);
  const bitmap = await createImageBitmap(await response.blob(), { colorSpaceConversion: 'none' });
  const expectedWidth = packed ? width * 2 : width;
  if (bitmap.width !== expectedWidth || bitmap.height !== height) {
    bitmap.close();
    throw new Error(`Invalid image dimensions: ${path}`);
  }
  const canvas = document.createElement('canvas');
  canvas.width = expectedWidth;
  canvas.height = height;
  const context = canvas.getContext('2d')!;
  context.drawImage(bitmap, 0, 0);
  bitmap.close();
  const pixels = context.getImageData(0, 0, canvas.width, canvas.height).data;
  const result = new DataTexture(
    new Uint8Array(pixels), expectedWidth, height, RGBAFormat, UnsignedByteType,
  );
  result.colorSpace = NoColorSpace;
  result.minFilter = result.magFilter = NearestFilter;
  result.needsUpdate = true;
  return result;
}

function openCanvas2D(images: DataTexture[]) {
  const canvas = document.createElement('canvas');
  canvas.width = width;
  canvas.height = height;
  const context = canvas.getContext('2d', { alpha: false });
  if (!context) throw new Error('Canvas 2D is unavailable');
  const output = context.createImageData(width, height);
  const [original, ...packedLayers] = images.map(image => image.image.data as Uint8Array);
  const linearBytes = Float32Array.from({ length: 256 }, (_, byte) => {
    const s = byte / 255;
    return s <= .04045 ? s / 12.92 : ((s + .055) / 1.055) ** 2.4;
  });
  const srgbBytes = Uint8ClampedArray.from({ length: 65536 }, (_, position) => {
    const l = position / 65535;
    return Math.round(255 * (l <= .0031308 ? 12.92 * l : 1.055 * l ** (1 / 2.4) - .055));
  });
  const rowSize = width * 4;
  const layers = packedLayers.map(packed => {
    const unpacked = new Uint16Array(original.length);
    for (let y = 0; y < height; y++) {
      const row = y * rowSize;
      for (let x = 0; x < rowSize; x++) {
        unpacked[row + x] = 256 * packed[2 * row + x] + packed[2 * row + rowSize + x];
      }
    }
    return unpacked;
  });
  const draw = () => {
    const changes = weights.flatMap((weight, i) => weight.value === 1 ? [] :
      [{ delta: weight.value - 1, layer: layers[i] }]);
    if (changes.length === 0) {
      output.data.set(original);
    } else {
      for (let i = 0; i < original.length; i += 4) {
        for (let channel = i; channel < i + 3; channel++) {
          let linear = linearBytes[original[channel]];
          let added = 0;
          for (const { delta, layer } of changes) {
            const amount = delta * layer[channel] / 65535;
            if (delta < 0) linear += amount;
            else added += amount;
          }
          linear = Math.max(linear, 0);
          if (added > 0) {
            const capped = Math.min(linear, .999999);
            const hdr = .97 * capped / (1 - capped) + added;
            linear = hdr / (hdr + .97);
          }
          output.data[channel] = srgbBytes[Math.round(linear * 65535)];
        }
        output.data[i + 3] = 255;
      }
    }
    context.putImageData(output, 0, 0);
  };
  return { canvas, draw };
}

async function init() {
  const images = await Promise.all([
    readPixels('Image/01.webp', false),
    ...lamps.map((_, i) => readPixels(`layers/0${i + 1}.png`, true)),
  ]);
  const scene = new Scene();
  const camera = new OrthographicCamera(-1, 1, 1, -1, .1, 10);
  camera.position.z = 1;
  const coords = vec2(uv().x, uv().y.oneMinus());
  const srgb = texture(images[0], coords).rgb;
  const base = mix(srgb.div(12.92), pow(srgb.add(.055).div(1.055), 2.4), step(.04045, srgb));
  let linearDimmed = base.add(0);
  let added = base.mul(0);
  weights.forEach((weight, i) => {
    const high = texture(images[i + 1], vec2(coords.x.mul(.5), coords.y)).rgb;
    const low = texture(images[i + 1], vec2(coords.x.mul(.5).add(.5), coords.y)).rgb;
    const layer = high.mul(256).add(low).div(257);
    const excess = weight.sub(1);
    linearDimmed = linearDimmed.add(layer.mul(min(excess, 0)));
    added = added.add(layer.mul(max(excess, 0)));
  });
  const dimmed = max(linearDimmed, 0);
  const K = .97;
  // Invert and reapply the same Reinhard curve only for channels with added light.
  const capped = min(dimmed, .999999);
  const hdr = capped.mul(K).div(capped.oneMinus()).add(added);
  const relit = mix(dimmed, hdr.div(hdr.add(K)), step(.00000001, added));
  const material = new MeshBasicNodeMaterial({ depthTest: false, toneMapped: false });
  material.colorNode = relit;
  scene.add(new Mesh(new PlaneGeometry(2, 2), material));

  const open = async (forceWebGL: boolean) => {
    const candidate = new WebGPURenderer({ forceWebGL, alpha: false, antialias: false });
    try {
      candidate.outputColorSpace = SRGBColorSpace;
      await candidate.init();
      candidate.setSize(width, height, false);
      candidate.render(scene, camera);
      return candidate;
    } catch (error) {
      candidate.onDeviceLost = () => {};
      candidate.dispose();
      throw error;
    }
  };
  const forceWebGL = new URLSearchParams(location.search).get('renderer') === 'webgl';
  const adapter = forceWebGL ? null : await navigator.gpu?.requestAdapter().catch(() => null);
  // Software-only WebGPU adapters can lose the graphics device during rendering.
  let draw: () => void;
  const mount = (canvas: HTMLCanvasElement, update: () => void) => {
    canvas.setAttribute('aria-label', '雨夜巷子灯光预览');
    container.replaceChildren(canvas);
    draw = update;
    draw();
  };
  const mountCpu = () => {
    const cpu = openCanvas2D(images);
    mount(cpu.canvas, cpu.draw);
  };
  try {
    if (adapter && !adapter.info?.isFallbackAdapter) {
      try {
        renderer = await open(false);
      } catch (error) {
        console.warn('WebGPU initialization failed, trying WebGL 2:', error);
        renderer = await open(true);
      }
    } else {
      renderer = await open(true);
    }
    mount(renderer.domElement, () => renderer.render(scene, camera));
    renderer.onDeviceLost = async () => {
      try {
        renderer = await open(true);
        mount(renderer.domElement, () => renderer.render(scene, camera));
      } catch {
        mountCpu();
      }
    };
  } catch {
    mountCpu();
  }
  const updateWeather = await weather(images, () => weights.map(w => w.value));
  let frame = 0;
  render = () => {
    if (!frame) frame = requestAnimationFrame(() => {
      frame = 0;
      draw();
      updateWeather();
    });
  };
  controls.disabled = false;
  status.textContent = '';
  playSequence();
}

init().catch((error: unknown) => {
  console.error(error);
  document.querySelector<HTMLDetailsElement>('#panel')!.open = true;
  status.textContent = '无法加载照片或初始化画面。';
});
