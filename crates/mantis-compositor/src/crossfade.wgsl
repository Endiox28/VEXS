// MantisStudio GPU crossfade transition shader.

@group(0) @binding(0)
var tex_outgoing: texture_2d<f32>;

@group(0) @binding(1)
var tex_incoming: texture_2d<f32>;

@group(0) @binding(2)
var blend_sampler: sampler;

struct CrossfadeUniforms {
    // Interpolated blend factor in [0.0, 1.0], plus 16-byte alignment padding.
    progress: f32,
    _pad0: f32,
    _pad1: f32,
    _pad2: f32,
}

@group(1) @binding(0)
var<uniform> uniforms: CrossfadeUniforms;

struct VertexOutput {
    @builtin(position) clip_position: vec4<f32>,
    @location(0) uv: vec2<f32>,
}

@vertex
fn vs_fullscreen(@builtin(vertex_index) vid: u32) -> VertexOutput {
    let x = f32(i32(vid & 1u) * 4 - 1);
    let y = f32(i32((vid >> 1u) & 1u) * 4 - 1);

    var out: VertexOutput;
    out.clip_position = vec4<f32>(x, y, 0.0, 1.0);
    out.uv = vec2<f32>((x + 1.0) * 0.5, (1.0 - y) * 0.5);
    return out;
}

@fragment
fn fs_crossfade(in: VertexOutput) -> @location(0) vec4<f32> {
    let from_color = textureSample(tex_outgoing, blend_sampler, in.uv);
    let to_color = textureSample(tex_incoming, blend_sampler, in.uv);
    return mix(from_color, to_color, clamp(uniforms.progress, 0.0, 1.0));
}
