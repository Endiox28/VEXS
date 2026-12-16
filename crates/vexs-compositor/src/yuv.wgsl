// VEXS GPU RGBA8 -> YUV420P / NV12 compute shader (BT.601 studio range, 2x2 chroma subsampling).

struct YuvConvertUniforms {
    width: u32,
    height: u32,
    // 0 = YUV420P (Y + U + V), 1 = NV12 (Y + interleaved UV)
    mode: u32,
    _pad: u32,
}

@group(0) @binding(0)
var src_tex: texture_2d<f32>;

@group(0) @binding(1)
var<storage, read_write> dst_words: array<u32>;

@group(0) @binding(2)
var<uniform> params: YuvConvertUniforms;

fn rgb_to_y(rgb: vec3<f32>) -> u32 {
    let y = 16.0 + (65.481 * rgb.r + 128.553 * rgb.g + 24.966 * rgb.b);
    return u32(clamp(round(y), 0.0, 255.0));
}

fn rgb_to_u(rgb: vec3<f32>) -> u32 {
    let u = 128.0 + (-37.797 * rgb.r - 74.203 * rgb.g + 112.0 * rgb.b);
    return u32(clamp(round(u), 0.0, 255.0));
}

fn rgb_to_v(rgb: vec3<f32>) -> u32 {
    let v = 128.0 + (112.0 * rgb.r - 93.786 * rgb.g - 18.214 * rgb.b);
    return u32(clamp(round(v), 0.0, 255.0));
}

fn sample_quad_avg(q: u32, chroma_w: u32) -> vec3<f32> {
    let cx = i32((q % chroma_w) * 2u);
    let cy = i32((q / chroma_w) * 2u);
    let c00 = textureLoad(src_tex, vec2<i32>(cx, cy), 0).rgb;
    let c10 = textureLoad(src_tex, vec2<i32>(cx + 1, cy), 0).rgb;
    let c01 = textureLoad(src_tex, vec2<i32>(cx, cy + 1), 0).rgb;
    let c11 = textureLoad(src_tex, vec2<i32>(cx + 1, cy + 1), 0).rgb;
    return (c00 + c10 + c01 + c11) * 0.25;
}

@compute @workgroup_size(256, 1, 1)
fn cs_rgba_to_yuv(@builtin(global_invocation_id) gid: vec3<u32>) {
    let w = params.width;
    let h = params.height;
    let y_bytes = w * h;
    let y_words = (y_bytes + 3u) / 4u;
    let chroma_w = w / 2u;
    let chroma_h = h / 2u;
    let chroma_quads = chroma_w * chroma_h;
    let word_idx = gid.x;

    // 1. Luminance Y plane (4 consecutive Y bytes packed per u32).
    if (word_idx < y_words) {
        let base_px = word_idx * 4u;
        var packed = 0u;
        for (var k = 0u; k < 4u; k = k + 1u) {
            let px = base_px + k;
            if (px < y_bytes) {
                let x = i32(px % w);
                let y = i32(px / w);
                let rgb = textureLoad(src_tex, vec2<i32>(x, y), 0).rgb;
                packed = packed | (rgb_to_y(rgb) << (k * 8u));
            }
        }
        dst_words[word_idx] = packed;
        return;
    }

    // 2. Chrominance planes.
    if (params.mode == 1u) {
        // NV12 interleaved UV pairs: [U0, V0, U1, V1] per u32.
        let uv_bytes = chroma_quads * 2u;
        let uv_words = (uv_bytes + 3u) / 4u;
        let rel = word_idx - y_words;
        if (rel >= uv_words) {
            return;
        }
        let q0 = rel * 2u;
        var packed = 0u;
        if (q0 < chroma_quads) {
            let avg0 = sample_quad_avg(q0, chroma_w);
            packed = packed | rgb_to_u(avg0) | (rgb_to_v(avg0) << 8u);
        }
        let q1 = q0 + 1u;
        if (q1 < chroma_quads) {
            let avg1 = sample_quad_avg(q1, chroma_w);
            packed = packed | (rgb_to_u(avg1) << 16u) | (rgb_to_v(avg1) << 24u);
        }
        dst_words[word_idx] = packed;
    } else {
        // YUV420P planar U followed by planar V (4 samples packed per u32).
        let plane_words = (chroma_quads + 3u) / 4u;
        let rel = word_idx - y_words;
        if (rel < plane_words) {
            let base_q = rel * 4u;
            var packed = 0u;
            for (var k = 0u; k < 4u; k = k + 1u) {
                let q = base_q + k;
                if (q < chroma_quads) {
                    let avg = sample_quad_avg(q, chroma_w);
                    packed = packed | (rgb_to_u(avg) << (k * 8u));
                }
            }
            dst_words[word_idx] = packed;
        } else if (rel < plane_words * 2u) {
            let v_rel = rel - plane_words;
            let base_q = v_rel * 4u;
            var packed = 0u;
            for (var k = 0u; k < 4u; k = k + 1u) {
                let q = base_q + k;
                if (q < chroma_quads) {
                    let avg = sample_quad_avg(q, chroma_w);
                    packed = packed | (rgb_to_v(avg) << (k * 8u));
                }
            }
            dst_words[word_idx] = packed;
        }
    }
}
