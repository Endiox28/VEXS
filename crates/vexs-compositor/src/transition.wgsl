// =============================================================================
// VEXS Unified GPU Transition Shader
//
// Supports Level 1 built-in transitions:
//   0 = Cut (fallback)
//   1 = Crossfade
//   2 = Slide (4 directions: 0=Left, 1=Right, 2=Up, 3=Down)
//   3 = Wipe (directional angle + soft edge)
//   4 = ZoomRotate (intensity + rotation angle)
//   5 = LumaMatte (grayscale mask texture + softness)
// =============================================================================

struct VertexOutput {
    @builtin(position) position: vec4<f32>,
    @location(0) uv: vec2<f32>,
};

struct TransitionUniforms {
    progress: f32,
    kind: u32,
    direction: u32,
    intensity: f32,
    angle_rad: f32,
    softness: f32,
    time_sec: f32,
    _pad: f32,
    color: vec4<f32>,
};

@group(0) @binding(0) var tex_outgoing: texture_2d<f32>;
@group(0) @binding(1) var tex_incoming: texture_2d<f32>;
@group(0) @binding(2) var blend_sampler: sampler;
@group(0) @binding(3) var tex_luma_mask: texture_2d<f32>;

@group(1) @binding(0) var<uniform> params: TransitionUniforms;

@vertex
fn vs_fullscreen(@builtin(vertex_index) vid: u32) -> VertexOutput {
    var positions = array<vec2<f32>, 3>(
        vec2<f32>(-1.0, -1.0),
        vec2<f32>( 3.0, -1.0),
        vec2<f32>(-1.0,  3.0),
    );
    let pos = positions[vid];
    var out: VertexOutput;
    out.position = vec4<f32>(pos, 0.0, 1.0);
    out.uv = vec2<f32>((pos.x + 1.0) * 0.5, (1.0 - pos.y) * 0.5);
    return out;
}

@fragment
fn fs_transition(in: VertexOutput) -> @location(0) vec4<f32> {
    let t = clamp(params.progress, 0.0, 1.0);
    let uv = in.uv;

    // 1: Crossfade (or fallback)
    if (params.kind == 1u || params.kind == 0u) {
        let a = textureSample(tex_outgoing, blend_sampler, uv);
        let b = textureSample(tex_incoming, blend_sampler, uv);
        return mix(a, b, t);
    }

    // 2: Slide (0=Left, 1=Right, 2=Up, 3=Down)
    if (params.kind == 2u) {
        var dir = vec2<f32>(-1.0, 0.0);
        if (params.direction == 1u) {
            dir = vec2<f32>(1.0, 0.0);
        } else if (params.direction == 2u) {
            dir = vec2<f32>(0.0, -1.0);
        } else if (params.direction == 3u) {
            dir = vec2<f32>(0.0, 1.0);
        }
        let uv_a = uv - dir * t;
        let uv_b = uv - dir * (t - 1.0);
        let a = textureSample(tex_outgoing, blend_sampler, clamp(uv_a, vec2<f32>(0.0), vec2<f32>(1.0)));
        let b = textureSample(tex_incoming, blend_sampler, clamp(uv_b, vec2<f32>(0.0), vec2<f32>(1.0)));

        let in_b = uv_b.x >= 0.0 && uv_b.x <= 1.0 && uv_b.y >= 0.0 && uv_b.y <= 1.0;
        let in_a = uv_a.x >= 0.0 && uv_a.x <= 1.0 && uv_a.y >= 0.0 && uv_a.y <= 1.0;
        if (in_b) {
            return b;
        }
        if (in_a) {
            return a;
        }
        return params.color;
    }

    // 3: Wipe with configurable angle and soft edge
    if (params.kind == 3u) {
        let a = textureSample(tex_outgoing, blend_sampler, uv);
        let b = textureSample(tex_incoming, blend_sampler, uv);
        let c = cos(params.angle_rad);
        let s = sin(params.angle_rad);
        let axis = vec2<f32>(c, s);
        let proj = dot(uv - vec2<f32>(0.5), axis);
        let max_extent = 0.5 * (abs(c) + abs(s));
        let norm_proj = (proj / max(max_extent, 0.001)) * 0.5 + 0.5;
        let soft = clamp(params.softness, 0.002, 0.5);
        let threshold = mix(-soft, 1.0 + soft, t);
        let mask = 1.0 - smoothstep(threshold - soft, threshold + soft, norm_proj);
        return mix(a, b, mask);
    }

    // 4: ZoomRotate
    if (params.kind == 4u) {
        let center = vec2<f32>(0.5, 0.5);
        let zoom_amp = max(params.intensity, 0.05) * 0.8;
        let angle = params.angle_rad * 0.5;

        let rot_a = t * angle;
        let scale_a = 1.0 / (1.0 + t * zoom_amp);
        let da = (uv - center) * scale_a;
        let ca = cos(rot_a);
        let sa = sin(rot_a);
        let uv_a = vec2<f32>(da.x * ca - da.y * sa, da.x * sa + da.y * ca) + center;

        let rot_b = (t - 1.0) * angle;
        let scale_b = 1.0 / (1.0 + (1.0 - t) * zoom_amp);
        let db = (uv - center) * scale_b;
        let cb = cos(rot_b);
        let sb = sin(rot_b);
        let uv_b = vec2<f32>(db.x * cb - db.y * sb, db.x * sb + db.y * cb) + center;

        let a = textureSample(tex_outgoing, blend_sampler, clamp(uv_a, vec2<f32>(0.0), vec2<f32>(1.0)));
        let b = textureSample(tex_incoming, blend_sampler, clamp(uv_b, vec2<f32>(0.0), vec2<f32>(1.0)));
        return mix(a, b, smoothstep(0.0, 1.0, t));
    }

    // 5: LumaMatte
    let a = textureSample(tex_outgoing, blend_sampler, uv);
    let b = textureSample(tex_incoming, blend_sampler, uv);
    let luma_sample = textureSample(tex_luma_mask, blend_sampler, uv);
    let luma = dot(luma_sample.rgb, vec3<f32>(0.299, 0.587, 0.114));
    let soft = clamp(params.softness, 0.005, 0.5);
    let threshold = mix(-soft, 1.0 + soft, t);
    let mask = 1.0 - smoothstep(threshold - soft, threshold + soft, luma);
    return mix(a, b, mask);
}
