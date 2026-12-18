import assert from 'node:assert/strict'
import { readFile } from 'node:fs/promises'
import init, { GpuTrainer, TextureSet, encodeBc1, decodeBc1, mipmaps, mipmapsFloat, psnr } from '../pkg/tsnc.js'

await init({ module_or_path: await readFile(new URL('../pkg/tsnc_bg.wasm', import.meta.url)) })
const input = new Uint8Array(16 * 16 * 4 * 3)
for (let i = 0; i < input.length; i += 4) {
  input.set([i % 256, (i >> 2) % 256, (i >> 10) * 100, 255], i)
}
// Unsupported compute should reject cleanly and leave the CPU codec usable.
if (!globalThis.navigator?.gpu) {
  await assert.rejects(GpuTrainer.create(input, 16, 16, 3), /WebGPU/)
}
const image = input.subarray(0, 1024)
assert.equal(psnr(image, image, 16, 16, 4), -1)
const compressed = encodeBc1(image, 16, 16)
assert.equal(compressed.length, 128)
assert.ok(psnr(image, decodeBc1(compressed, 16, 16), 16, 16, 4) > 15)
assert.equal(mipmaps(image, 16, 16, 4, 2, 1, false).length, (64 + 16) * 4)
assert.deepEqual(mipmapsFloat(Float32Array.of(1, 2, 3, 4), 2, 2, 1, 1, 1, true), Float32Array.of(2.5))
assert.throws(() => new TextureSet(image), Error)
assert.throws(() => encodeBc1(image, 0xffffffff, 0xffffffff), Error)
assert.throws(() => TextureSet.encode(image, 16, 16, 3, 2, 8), Error)

const trained = TextureSet.encode(input, 16, 16, 3, 2, 8)
const bytes = trained.toBytes()
trained.free()
assert.equal(new TextDecoder().decode(bytes.subarray(0, 4)), 'TSNC')
assert.throws(() => new TextureSet(bytes.subarray(0, bytes.length - 1)), Error)
const set = new TextureSet(bytes)
const info = JSON.parse(set.info())
assert.equal(info.textureCount, 3)
assert.equal(info.latents.length, 2)
assert.equal(set.latent(0, 0).length, 128)
assert.deepEqual(set.toBytes(), bytes)
assert.throws(() => set.latent(2, 0), Error)
assert.throws(() => set.decode(3, 0), Error)
assert.throws(() => set.decode(0, 32), Error)
for (let i = 0; i < 3; i++) {
  for (let level = 0; level < info.latents[0].mipCount; level++) {
    assert.equal(set.decode(i, level).length, (16 >> level) ** 2 * 4)
  }
}
set.free()

if (process.env.TSNC_TEST_DATA) {
  for (const name of ['test1.tsnc', 'test2.tsnc']) {
    const file = await readFile(process.env.TSNC_TEST_DATA + '/' + name)
    const fixture = new TextureSet(file)
    const { latents, textureCount } = JSON.parse(fixture.info())
    const { width, height, mipCount } = latents[0]
    const level = mipCount - 1
    for (let i = 0; i < textureCount; i++) {
      assert.equal(fixture.decode(i, level).length,
        Math.max(1, width >> level) * Math.max(1, height >> level) * 4)
    }
    if (name === 'test2.tsnc') {
      const blocks = new Uint8Array(32)
      const samples = new Uint8Array(16)
      for (let i = 0; i < 4; i++) {
        const block = fixture.latent(i, 0).subarray(0, 8)
        blocks.set(block, i * 8)
        samples.set(block.subarray(0, 4), i * 4)
      }
      const pixel = new DataView(fixture.decodePixel(samples).buffer)
      assert.deepEqual([0, 4, 8, 12].map(pos => pixel.getUint32(pos, true)),
        [4288122996, 4294934398, 4278207988, 4278190080])
      assert.equal(new DataView(fixture.decodeBlock(blocks).buffer).getUint32(0, true), 4288715642)
    }
    fixture.free()
    console.log('Decoded', name)
  }
}
console.log('Wasm integration passed')
