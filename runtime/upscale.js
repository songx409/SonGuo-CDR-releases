'use strict';

const fs = require('fs');
const path = require('path');
const os = require('os');
const sharp = require('sharp');
const ort = require('onnxruntime-node');
const { execFileSync } = require('child_process');
const { performance } = require('perf_hooks');

function argument(name) {
  const index = process.argv.indexOf(name);
  return index >= 0 && index + 1 < process.argv.length ? process.argv[index + 1] : '';
}

function fail(message) {
  process.stderr.write(String(message) + '\n');
  process.exitCode = 1;
}

function emit(obj) {
  process.stdout.write(JSON.stringify(obj) + '\n');
}

const MODEL_SCALE = 4; // realesrgan-x4plus is a native 4x network.

function adapter() {
  if (process.platform !== 'win32' || process.env.SONGUO_CDR_AI_DEVICE === 'cpu') return null;
  const ai = path.resolve(__dirname, '../ai');
  try {
    const data = execFileSync(path.join(ai, 'runtime/python.exe'), ['-B', path.join(ai, 'adapter.py')],
      { windowsHide: true, timeout: 5000, encoding: 'utf8' });
    return JSON.parse(data);
  } catch {
    return null;
  }
}

async function infer(raw, outBuf, backend, index, scale, memory) {
  const { width: W, height: H, channels } = raw.info;
  const { session, tile } = backend;
  const pad = 16;
  const inputName = session.inputNames[0];
  const outW = W * MODEL_SCALE;
  const cols = Math.ceil(W / tile);
  const rows = Math.ceil(H / tile);
  const totalTiles = cols * rows;
  const started = performance.now();
  const device = backend.gpu ? 'GPU · ' + backend.gpu.name : 'CPU';
  const report = data => emit({ ...data, device, index, width: W, height: H, scale, memory });
  report({ event: 'start', tiles: totalTiles });

  let processed = 0;
  for (let ty = 0; ty < rows; ty += 1) {
    for (let tx = 0; tx < cols; tx += 1) {
      const x0 = tx * tile;
      const y0 = ty * tile;
      const tw = Math.min(tile, W - x0);
      const th = Math.min(tile, H - y0);

      // Padded, clamped source region for this tile.
      const px0 = Math.max(0, x0 - pad);
      const py0 = Math.max(0, y0 - pad);
      const px1 = Math.min(W, x0 + tw + pad);
      const py1 = Math.min(H, y0 + th + pad);
      const pw = px1 - px0;
      const ph = py1 - py0;

      const plane = pw * ph;
      const values = new Float32Array(plane * 3);
      for (let yy = 0; yy < ph; yy += 1) {
        for (let xx = 0; xx < pw; xx += 1) {
          const sidx = ((py0 + yy) * W + (px0 + xx)) * channels;
          const didx = yy * pw + xx;
          const r = raw.data[sidx] || 0;
          const g = channels > 1 ? (raw.data[sidx + 1] || 0) : r;
          const b = channels > 2 ? (raw.data[sidx + 2] || 0) : r;
          values[didx] = r / 255;
          values[plane + didx] = g / 255;
          values[plane * 2 + didx] = b / 255;
        }
      }

      const result = await session.run({ [inputName]: new ort.Tensor('float32', values, [1, 3, ph, pw]) });
      const tensor = result[session.outputNames[0]];
      const opw = pw * MODEL_SCALE;
      const oph = ph * MODEL_SCALE;
      const oplane = opw * oph;

      if (!tensor || tensor.dims.join() !== [1, 3, oph, opw].join()) throw Error('模型输出尺寸异常');
      const pixels = tensor.data;
      // Copy only the region that belongs to this (unpadded) tile into the canvas.
      const offX = (x0 - px0) * MODEL_SCALE;
      const offY = (y0 - py0) * MODEL_SCALE;
      const dw = tw * MODEL_SCALE;
      const dh = th * MODEL_SCALE;
      for (let yy = 0; yy < dh; yy += 1) {
        for (let xx = 0; xx < dw; xx += 1) {
          const sidx = (offY + yy) * opw + (offX + xx);
          const destX = x0 * MODEL_SCALE + xx;
          const destY = y0 * MODEL_SCALE + yy;
          const didx = (destY * outW + destX) * 3;
          for (let channel = 0; channel < 3; channel++) {
            const value = pixels[sidx + channel * oplane];
            if (!Number.isFinite(value)) throw Error('显卡或模型返回无效像素');
            outBuf[didx + channel] = Math.round(Math.max(0, Math.min(1, value)) * 255);
          }
        }
      }

      tensor.dispose();
      processed += 1;
      const seconds = (performance.now() - started) / 1000;
      const speed = processed / seconds;
      report({ event: 'tile', done: processed, total: totalTiles, speed, eta: (totalTiles - processed) / speed });
    }
  }

}

async function release(backend) {
  const session = backend.session;
  backend.session = null;
  if (session) await session.release().catch(() => {});
}

async function upscale(job, index, backend, model, scale) {
  const { input, output } = job;
  if (!fs.existsSync(input)) throw Error('找不到输入图片，请重新选择');
  const source = sharp(input, { failOn: 'error' });
  const meta = await source.metadata();
  // Include the native 4x canvas, the encoder, alpha and working buffers.
  const bytes = meta.width * meta.height * (64 + scale * scale * 8) + 512 * 1024 ** 2;
  const memory = Math.ceil(bytes / 1024 ** 2);
  if (bytes > os.freemem() * 0.8 || meta.width * meta.height * 48 > require('buffer').constants.MAX_LENGTH) {
    throw Error('预计需要 ' + memory + ' MB 内存，请缩小输入图或释放内存后重试');
  }
  const raw = await source.clone().rotate().toColourspace('srgb').removeAlpha().raw().toBuffer({ resolveWithObject: true });
  const { width, height } = raw.info;
  const outBuf = Buffer.alloc(width * height * 48);
  for (;;) {
    try {
      if (!backend.session) {
        const options = backend.gpu ? {
          executionProviders: [{ name: 'dml', deviceId: backend.gpu.id }],
          enableMemPattern: false, executionMode: 'sequential'
        } : { executionProviders: ['cpu'] };
        backend.session = await ort.InferenceSession.create(model, options);
      }
      await infer(raw, outBuf, backend, index, scale, memory);
      break;
    } catch (error) {
      const smaller = backend.session && backend.tile > 96;
      await release(backend);
      if (smaller) backend.tile = 96;
      else if (backend.gpu) {
        backend.gpu = null;
        backend.tile = 128;
      } else throw error;
      emit({ event: 'retry', index, message: smaller ? '正在减小分块重试' : '显卡不可用，切换到 CPU 模型' });
    }
  }
  const w = width * scale, h = height * scale;
  let image = sharp(outBuf, { raw: { width: width * 4, height: height * 4, channels: 3 } });
  if (scale !== MODEL_SCALE) image = image.resize(w, h, { fit: 'fill' });
  if (meta.hasAlpha) {
    const alpha = await source.clone().rotate().resize(w, h, { fit: 'fill' }).extractChannel('alpha').raw().toBuffer();
    const rgb = await image.raw().toBuffer();
    image = sharp(rgb, { raw: { width: w, height: h, channels: 3 } })
      .joinChannel(alpha, { raw: { width: w, height: h, channels: 1 } });
  }
  fs.mkdirSync(path.dirname(output), { recursive: true });
  await image.png({ compressionLevel: 3 }).toFile(output);
  emit({ event: 'done', index, width: w, height: h, scale, output, device: backend.gpu ? 'GPU · ' + backend.gpu.name : 'CPU' });
}

async function main() {
  const model = argument('--model');
  const scale = Math.max(2, Math.min(4, Math.round(Number(argument('--scale')) || 4)));
  const batch = argument('--batch');
  const jobs = batch ? JSON.parse(fs.readFileSync(batch, 'utf8')) : [{ input: argument('--input'), output: argument('--output') }];
  if (!fs.existsSync(model)) throw Error('缺少 Real-ESRGAN 模型');
  const gpu = adapter();
  const tile = Number(argument('--tile')) || (gpu && gpu.vram >= 4096 ? 224 : 128);
  const backend = { gpu, tile: Math.max(32, Math.min(320, Math.floor(tile))), session: null };
  try {
    for (const [index, job] of jobs.entries()) {
      try {
        await upscale(job, index, backend, model, scale);
      } catch (err) {
        if (!batch) throw err;
        const message = /unsupported image format|corrupt header/i.test(err.message)
          ? '图片损坏或格式不受支持' : err.message;
        emit({ event: 'error', index, message });
      }
    }
  } finally {
    await release(backend);
  }
}

main().catch(error => fail(error && error.stack ? error.stack : error));
