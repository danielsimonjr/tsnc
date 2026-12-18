// Copyright (C) 2026 Intel Corporation
// SPDX-License-Identifier: MIT
//
// WebGPU port of the TSNC backward and Adam kernels. Each train invocation
// differentiates one sample. A subsequent dispatch performs one Adam update
// per scalar, after all writes to the gradient accumulators are visible.

struct Settings {
    width: u32,
    height: u32,
    textures: u32,
    latents: u32,
    hidden: u32,
    activation: u32,
    step: u32,
    batch: u32,
    lr_mlp: f32,
    lr_latent: f32,
    inverse_bias1: f32,
    inverse_bias2: f32,
    // (width, height, starting parameter index, unused)
    surfaces: array<vec4u, 4>,
}

struct Parameter {
    value: f32,
    first: f32,
    second: f32,
    gradient: atomic<i32>,
    delta: f32,
    last_gradient: f32,
}

@group(0) @binding(0) var<uniform> cfg: Settings;
@group(0) @binding(1) var<storage, read> pixels: array<u32>;
@group(0) @binding(2) var<storage, read_write> params: array<Parameter>;
@group(0) @binding(3) var<storage, read_write> metrics: array<atomic<u32>>;

// WebGPU has no portable atomic float add. With at most 4096 samples,
// 4096 * 7 * 65536 fits i32. Every sample contributes at most once per
// parameter. The fixed-point reduction is independent of invocation order.
const SCALE = 65536.0;
fn accumulate(index: u32, gradient: f32) {
    let g = i32(round(clamp(gradient, -7.0, 7.0) * SCALE));
    if g != 0 {
        atomicAdd(&params[index].gradient, g);
    }
}

// Return activation and its derivative. Keep GELU consistent with decode.rs.
fn activate(x: f32) -> vec2f {
    switch cfg.activation {
        case 1u: {
            let s = 1.0 / (1.0 + exp(-x));
            return vec2f(x * s, s + x * s * (1.0 - s));
        }
        case 2u: {
            let r = 0.544790 + x * x;
            let a = 0.5 * (1.0 + x / sqrt(r));
            return vec2f(x * a, a + 0.5 * x * 0.544790 / (r * sqrt(r)));
        }
        default: {
            return vec2f(max(x, 0.0), select(0.0, 1.0, x > 0.0));
        }
    }
}

// Each layer stores input-major weights followed by output biases. Two
// hidden layers of at most 32 units are followed by a linear RGB output.
alias Channels = array<f32, 32>;
fn forward(base: u32, ins: u32, outs: u32,
           x: ptr<function, Channels>, y: ptr<function, Channels>) {
    for (var j = 0u; j < outs; j++) {
        var sum = params[base + ins * outs + j].value;
        for (var i = 0u; i < ins; i++) {
            sum += (*x)[i] * params[base + i * outs + j].value;
        }
        (*y)[j] = sum;
    }
}

fn apply_activation(y: ptr<function, Channels>, derivative: ptr<function, Channels>) {
    for (var i = 0u; i < cfg.hidden; i++) {
        let a = activate((*y)[i]);
        (*y)[i] = a.x;
        (*derivative)[i] = a.y;
    }
}

fn backward(base: u32, ins: u32, outs: u32, x: ptr<function, Channels>,
            dy: ptr<function, Channels>, dx: ptr<function, Channels>) {
    for (var j = 0u; j < outs; j++) {
        accumulate(base + ins * outs + j, (*dy)[j]);
    }
    for (var i = 0u; i < ins; i++) {
        var sum = 0.0;
        for (var j = 0u; j < outs; j++) {
            let index = base + i * outs + j;
            let d = (*dy)[j];
            accumulate(index, (*x)[i] * d);
            sum += params[index].value * d;
        }
        // dx contains the preceding activation's derivative on entry.
        (*dx)[i] *= sum;
    }
}

// A block has two RGB endpoints and sixteen selectors. Selectors are
// represented in interpolation order (0, 1/3, 2/3, 1), independent of the
// BC1 bit pattern and endpoint ordering chosen at checkpoint time.
fn latent_indices(surface: vec4u, uv: vec2f) -> vec2u {
    let p = min(vec2u(uv * vec2f(surface.xy)), surface.xy - vec2u(1u));
    let block_index = (p.y / 4u) * ((surface.x + 3u) / 4u) + p.x / 4u;
    let start = surface.z + block_index * 22u;
    return vec2u(start, start + 6u + (p.y % 4u) * 4u + p.x % 4u);
}

fn endpoint(index: u32, bits: u32) -> u32 {
    let levels = 1u << bits;
    let v = min(u32(params[index].value * f32(levels)), levels - 1u);
    let high = v << (8u - bits);
    return high | (high >> bits);
}

fn sample_latent(indices: vec2u, c: u32) -> f32 {
    let t = min(u32(4.0 * params[indices.y].value), 3u);
    let bits = select(5u, 6u, c == 1u);
    let a = endpoint(indices.x + c, bits);
    let b = endpoint(indices.x + 3u + c, bits);
    return f32((a * (3u - t) + b * t) / 3u) / 255.0;
}

// Deterministic PCG hash. Stratify over linear pixel indices to cover
// the entire image instead of repeatedly training a fixed crop.
fn sample_index(id: u32, area: u32) -> u32 {
    let state = (cfg.step * cfg.batch + id) * 747796405u + 2891336453u;
    let word = ((state >> ((state >> 28u) + 4u)) ^ state) * 277803737u;
    let random = (word >> 22u) ^ word;
    // Calculate floor(area * id / batch) without a 32-bit overflow.
    let stride = area / cfg.batch;
    let extra = area % cfg.batch;
    let a = stride * id + (extra * id) / cfg.batch;
    let b = stride * (id + 1u) + (extra * (id + 1u)) / cfg.batch;
    return a + random % max(1u, b - a);
}

@compute @workgroup_size(64)
fn train(@builtin(global_invocation_id) id: vec3u) {
    if id.x >= cfg.batch { return; }
    let area = cfg.width * cfg.height;
    let pixel = sample_index(id.x, area);
    let xy = vec2u(pixel % cfg.width, pixel / cfg.width);
    let uv = (vec2f(xy) + 0.5) / vec2f(f32(cfg.width), f32(cfg.height));

    var x: Channels;
    var dx: Channels;
    var indices: array<vec2u, 4>;
    for (var s = 0u; s < cfg.latents; s++) {
        indices[s] = latent_indices(cfg.surfaces[s], uv);
        for (var c = 0u; c < 3u; c++) {
            x[3u * s + c] = sample_latent(indices[s], c);
            dx[3u * s + c] = 1.0;
        }
    }

    let h = cfg.hidden;
    let outputs = 3u * cfg.textures;
    let layer1 = 13u * h;
    let layer2 = layer1 + (h + 1u) * h;
    var a: Channels;
    var b: Channels;
    var da: Channels;
    var db: Channels;
    var y: Channels;
    forward(0u, 12u, h, &x, &a);
    apply_activation(&a, &da);
    forward(layer1, h, h, &a, &b);
    apply_activation(&b, &db);
    forward(layer2, h, outputs, &b, &y);

    // Replace the prediction with the L1 loss derivative for backprop.
    var loss = 0.0;
    for (var image = 0u; image < cfg.textures; image++) {
        let rgba = unpack4x8unorm(pixels[image * area + pixel]);
        for (var c = 0u; c < 3u; c++) {
            let k = image * 3u + c;
            let diff = y[k] - rgba[c];
            loss += abs(diff);
            y[k] = sign(diff);
        }
    }
    atomicAdd(&metrics[0], u32(round(min(loss / f32(outputs), 15.0) * SCALE)));

    backward(layer2, h, outputs, &b, &y, &db);
    backward(layer1, h, h, &a, &db, &da);
    backward(0u, 12u, h, &x, &da, &dx);
    // Straight-through gradient for RGB565 and the 2-bit selector.
    for (var s = 0u; s < cfg.latents; s++) {
        let t = params[indices[s].y].value;
        var dt = 0.0;
        for (var c = 0u; c < 3u; c++) {
            let i = indices[s].x + c;
            let d = dx[3u * s + c];
            accumulate(i, d * (1.0 - t));
            accumulate(i + 3u, d * t);
            dt += d * (params[i + 3u].value - params[i].value);
        }
        accumulate(indices[s].y, dt);
    }
}

@compute @workgroup_size(64)
fn optimize(@builtin(global_invocation_id) id: vec3u, @builtin(num_workgroups) groups: vec3u) {
    let i = id.x + id.y * groups.x * 64u;
    if i >= arrayLength(&params) { return; }
    let grad = f32(atomicExchange(&params[i].gradient, 0)) / (SCALE * f32(cfg.batch));
    let m = 0.9 * params[i].first + 0.1 * grad;
    let v = 0.999 * params[i].second + 0.001 * grad * grad;
    let latent = i >= cfg.surfaces[0].z;
    let rate = select(cfg.lr_mlp, cfg.lr_latent, latent);
    let old = params[i].value;
    let updated = old - rate * m * cfg.inverse_bias1 / (sqrt(v * cfg.inverse_bias2) + 1.0e-8);
    let value = select(updated, clamp(updated, 0.0, 1.0), latent);
    params[i].first = m;
    params[i].second = v;
    params[i].value = value;
    params[i].delta = value - old;
    params[i].last_gradient = grad;
}
